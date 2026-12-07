"""Replay documented response fields through the public clients.

To run locally, set OLLAMA_OPENAPI_SPEC to docs/openapi.yaml from the Ollama
commit in tests/openapi-ref, then run pytest tests/test_response_fields.py.
"""

import json
import os
import sys
from copy import deepcopy
from functools import reduce
from operator import getitem
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from ollama import AsyncClient, Client

# Minimal surrounding data required by the public models when probing one field.
TOKEN = {'token': 'x', 'logprob': -0.5}
LOGPROBS = [{**TOKEN, 'top_logprobs': [TOKEN]}]
SEEDS = {
  'show': {'model_info': {'general.architecture': 'test'}, 'details': {'family': 'test'}},
  'list': {'models': [{}]},
  'chat': {'done': True, 'message': {'role': 'assistant', 'tool_calls': [{'function': {'name': 'lookup', 'arguments': {'city': 'Paris'}}}]}, 'logprobs': LOGPROBS},
  'generate': {'done': True, 'logprobs': LOGPROBS},
}
ROUTES = {'show': ('post', '/api/show'), 'list': ('get', '/api/tags'), 'chat': ('post', '/api/chat'), 'generate': ('post', '/api/generate')}
CASES = ['show', 'list', 'chat', 'generate', 'chat stream', 'generate stream']
SCALARS = {'string': ['sample'], 'integer': [37, 0], 'number': [-0.5], 'boolean': [True, False], 'null': [None]}

# Each exception names the exact response and field. Remove it when support lands.
CACHE = {'prompt_eval_cached_count': 'missing'}  # ollama/ollama-python#773
TOKEN_BYTES = {'logprobs[].bytes[]': 'missing', 'logprobs[].top_logprobs[].bytes[]': 'missing'}  # ollama/ollama-python#750
MESSAGE = {
  'message.tool_calls[].function.description': 'missing',  # SDK tool calls retain the function name and arguments.
  'message.images[]': 'model_type',  # Message.images expects wrapped Image objects on input.
}
KNOWN_GAPS = {
  'show': dict.fromkeys(('parser', 'renderer', 'template_source', 'thinking.values[]', 'thinking.default'), 'missing'),  # ShowResponse omits these rendering and thinking fields.
  'list': dict.fromkeys(('models[].remote_host', 'models[].remote_model'), 'missing'),  # ListResponse.Model omits the remote model metadata.
  'chat': {**CACHE, **TOKEN_BYTES, **MESSAGE},
  'generate': {**CACHE, **TOKEN_BYTES},
  'chat stream': MESSAGE,
  'generate stream': CACHE,
}


def resolve(spec, schema):
  while '$ref' in schema:
    schema = spec['components']['schemas'][schema['$ref'].removeprefix('#/components/schemas/')]
  return schema


def response_schema(spec, case):
  method, path = ROUTES[case.split()[0]]
  media = 'application/x-ndjson' if case.endswith(' stream') else 'application/json'
  return resolve(spec, spec['paths'][path][method]['responses']['200']['content'][media]['schema'])


def field_name(path):
  return ''.join('[]' if key == 0 else f'.{key}' for key in path).lstrip('.')


def probes(spec, schema, path=(), seed=None):
  """Yield a field path, a reply containing it, and the value the SDK should expose."""
  schema = resolve(spec, schema)
  if {'allOf', 'prefixItems', 'patternProperties'} & schema.keys():
    raise ValueError(f'Add a response sample for the schema at {field_name(path)}: {schema}')
  field_type = schema.get('type')
  is_object = field_type in (None, 'object')
  # Enums and explicit unions already specify the alternatives to sample.
  if isinstance(field_type, list) and {'enum', 'oneOf', 'anyOf'}.isdisjoint(schema):
    for member in field_type:
      yield from probes(spec, {**schema, 'type': member}, path, seed)
  elif is_object and schema.get('properties'):
    seed = dict(seed or {})
    children = {key: list(probes(spec, child, (*path, key), seed.get(key))) for key, child in schema['properties'].items()}
    for key in schema.get('required', []):
      _, required_value, _ = children[key][0]
      seed.setdefault(key, required_value)
    for key, samples in children.items():
      for location, fragment, value in samples:
        yield location, {**seed, key: fragment}, value
  elif field_type == 'array':
    for location, fragment, value in probes(spec, schema['items'], (*path, 0), seed[0] if seed else None):
      yield location, [fragment], value
  elif is_object and isinstance(schema.get('additionalProperties'), dict):
    for location, fragment, value in probes(spec, schema['additionalProperties'], (*path, 'example_key')):
      yield location, {'example_key': fragment}, value
  elif 'oneOf' in schema or 'anyOf' in schema:
    for variant in schema.get('oneOf', schema.get('anyOf', [])):
      yield from probes(spec, variant, path, seed)
  else:
    name = path[-1] if path else None
    if 'enum' in schema:
      values = schema['enum']
    elif field_type in (None, 'string') and (schema.get('format') == 'date-time' or name in ('created_at', 'modified_at')):
      values = ['2026-01-02T03:04:05Z']
    elif field_type in (None, 'string') and path[-2:] == ('images', 0):
      values = ['R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==']
    elif field_type in (None, 'boolean') and name == 'done':
      values = [True]  # A terminal NDJSON record must finish the stream.
    elif field_type == 'object':
      values = [{}] if schema.get('additionalProperties') is False else [seed or {'key': 'value'}]
    else:
      values = SCALARS.get(field_type)
      if values is None:
        raise ValueError(f'Add a response sample for {field_name(path)}: {schema}')
    for value in values:
      yield path, value, value


async def response_gaps(spec, case, client_type):
  method = case.split()[0]
  stream = case.endswith(' stream')
  http_method, route = ROUTES[method]

  def reply(request):
    assert (request.method.lower(), request.url.path) == (http_method, route)
    if method in ('chat', 'generate'):
      assert json.loads(request.content)['stream'] is stream
    return http_response

  client = client_type('http://ollama.test', transport=httpx.MockTransport(reply))
  call = getattr(client, method)
  args = [] if method == 'list' else ['example']
  kwargs = {'stream': stream} if method in ('chat', 'generate') else {}
  gaps = {}
  try:
    for path, payload, expected in probes(spec, response_schema(spec, case), seed=SEEDS[method]):
      name = field_name(path)
      if stream:
        first = {'done': False, **({'message': {'role': 'assistant'}} if method == 'chat' else {'response': 'partial'})}
        http_response = httpx.Response(200, content=f'{json.dumps(first)}\n{json.dumps(payload)}\n', headers={'content-type': 'application/x-ndjson'})
      else:
        http_response = httpx.Response(200, json=payload)
      try:
        result = call(*args, **kwargs)
        if client_type is AsyncClient:
          result = await result
        if stream:
          chunks = [chunk async for chunk in result] if client_type is AsyncClient else list(result)
          assert len(chunks) == 2 and chunks[-1].done is True
          result = chunks[-1]
      except ValidationError as exc:
        errors = exc.errors()
        if len(errors) != 1 or errors[0]['loc'] != path:
          raise
        gaps[name] = errors[0]['type']
        continue

      # JSON mode accounts for SDK representations such as datetime and modelinfo.
      data = result.model_dump(mode='json', by_alias=True, exclude_unset=True)
      try:
        actual = reduce(getitem, path, data)
      except (KeyError, IndexError):
        gaps[name] = 'missing'
      else:
        assert type(actual) is type(expected) and actual == expected, f'{case}.{name}: expected {expected!r}, got {actual!r}'
  finally:
    if client_type is AsyncClient:
      await client.close()
    else:
      client.close()
  return gaps


@pytest.fixture(scope='module')
def spec():
  if not (path := os.getenv('OLLAMA_OPENAPI_SPEC')):
    pytest.skip('set OLLAMA_OPENAPI_SPEC to run the pinned response-field checks')
  return yaml.safe_load(Path(path).read_bytes())


@pytest.fixture
def anyio_backend():
  return 'asyncio'


@pytest.mark.anyio
@pytest.mark.parametrize('client_type', [Client, AsyncClient], ids=lambda cls: cls.__name__)
@pytest.mark.parametrize('case', CASES)
async def test_response_fields(spec, case, client_type):
  gaps = await response_gaps(spec, case, client_type)
  known = KNOWN_GAPS[case]
  changes = [f'{field}: {reason}' for field, reason in gaps.items() if known.get(field) != reason]
  changes.extend(f'{field}: remove the resolved exception' for field in known.keys() - gaps.keys())
  if changes:
    pytest.fail(f'{client_type.__name__} {case}\n' + '\n'.join(sorted(changes)), pytrace=False)


@pytest.mark.anyio
async def test_new_stream_field_is_reported(spec):
  changed = deepcopy(spec)
  response_schema(changed, 'generate stream')['properties']['example_new_metric'] = {'type': 'integer'}
  assert (await response_gaps(changed, 'generate stream', Client))['example_new_metric'] == 'missing'


@pytest.mark.parametrize(
  ('schema', 'expected'),
  [
    ({'type': ['string', 'null']}, ['sample', None]),
    ({'type': ['string', 'null'], 'format': 'date-time'}, ['2026-01-02T03:04:05Z', None]),
    ({'type': ['string', 'null'], 'enum': ['ready']}, ['ready']),
    (
      {'type': ['object', 'null'], 'properties': {'items': {'type': ['array', 'null'], 'items': {'type': 'string'}}}},
      [{'items': ['sample']}, {'items': None}, None],
    ),
  ],
)
def test_nullable_field_samples(schema, expected):
  assert [payload for _, payload, _ in probes({}, schema, ('field',))] == expected


if __name__ == '__main__':
  # The weekly job compares this inventory before proposing a new spec pin.
  document = yaml.safe_load(Path(sys.argv[1]).read_bytes())
  inventory = []
  for scenario in CASES:
    for path, _, value in probes(document, response_schema(document, scenario), seed=SEEDS[scenario.split()[0]]):
      inventory.append(json.dumps([scenario, path, value], sort_keys=True))
  print('\n'.join(sorted(inventory)))
