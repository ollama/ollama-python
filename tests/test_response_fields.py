"""Check that the Python SDK preserves response fields documented in Ollama's OpenAPI spec.

To run locally, set OLLAMA_OPENAPI_SPEC to docs/openapi.yaml from the Ollama
commit in tests/openapi-ref, then run pytest tests/test_response_fields.py.
"""

import json
import os
from copy import deepcopy
from functools import reduce
from operator import getitem
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from ollama import Client

TOKEN = {'token': 'x', 'logprob': -0.5}
LOGPROBS = [{**TOKEN, 'top_logprobs': [TOKEN]}]
SEEDS = {
  'show': {'model_info': {'general.architecture': 'test'}, 'details': {'family': 'test'}},
  'list': {'models': []},  # The SDK requires models even when the spec does not.
  'chat': {'done': True, 'message': {'role': 'assistant', 'tool_calls': [{'function': {'name': 'lookup', 'arguments': {'city': 'Paris'}}}]}, 'logprobs': LOGPROBS},
  'generate': {'done': True, 'logprobs': LOGPROBS},
}
ROUTES = {'show': ('post', '/api/show'), 'list': ('get', '/api/tags'), 'chat': ('post', '/api/chat'), 'generate': ('post', '/api/generate')}
CASES = ['show', 'list', 'chat', 'generate', 'chat stream', 'generate stream']
SCALARS = {'string': ['sample'], 'integer': [37, 0], 'number': [-0.5], 'boolean': [True, False], 'null': [None]}

CACHE_GAPS = {'prompt_eval_cached_count': 'missing'}  # ollama/ollama-python#773
TOKEN_BYTES_GAPS = {'logprobs[].bytes[]': 'missing', 'logprobs[].top_logprobs[].bytes[]': 'missing'}  # ollama/ollama-python#750
MESSAGE_GAPS = {
  'message.tool_calls[].function.description': 'missing',
  'message.images[]': 'model_type',  # Message.images expects wrapped Image objects on input.
}
KNOWN_GAPS = {
  'show': dict.fromkeys(('parser', 'renderer', 'template_source', 'thinking.values[]', 'thinking.default'), 'missing'),
  'list': dict.fromkeys(('models[].remote_host', 'models[].remote_model'), 'missing'),
  'chat': {**CACHE_GAPS, **TOKEN_BYTES_GAPS, **MESSAGE_GAPS},
  'generate': {**CACHE_GAPS, **TOKEN_BYTES_GAPS},
  'chat stream': MESSAGE_GAPS,
  'generate stream': CACHE_GAPS,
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
  # ('models', 0, 'size') becomes 'models[].size'.
  return ''.join('[]' if key == 0 else f'.{key}' for key in path).lstrip('.')


def response_field_samples(spec, schema, path=(), seed=None):
  """Yield a field path, a reply containing it, and the value the SDK should expose."""
  schema = resolve(spec, schema)
  if {'allOf', 'prefixItems', 'patternProperties'} & schema.keys() or isinstance(schema.get('additionalProperties'), dict):
    raise ValueError(f'Add a response sample for the schema at {field_name(path)}: {schema}')
  field_type = schema.get('type')
  is_object = field_type in (None, 'object')
  if isinstance(field_type, list) and {'enum', 'oneOf', 'anyOf'}.isdisjoint(schema):
    for member in field_type:
      yield from response_field_samples(spec, {**schema, 'type': member}, path, seed)
  elif is_object and schema.get('properties'):
    seed = seed or {}
    for key, child in schema['properties'].items():
      for location, fragment, value in response_field_samples(spec, child, (*path, key), seed.get(key)):
        yield location, {**seed, key: fragment}, value
  elif field_type == 'array':
    for location, fragment, value in response_field_samples(spec, schema['items'], (*path, 0), seed[0] if seed else None):
      yield location, [fragment], value
  elif 'oneOf' in schema or 'anyOf' in schema:
    for variant in schema.get('oneOf', schema.get('anyOf', [])):
      yield from response_field_samples(spec, variant, path, seed)
  else:
    name = path[-1] if path else None
    if 'enum' in schema:
      values = schema['enum']
    elif field_type in (None, 'string') and (schema.get('format') == 'date-time' or name in ('created_at', 'modified_at')):
      values = ['2026-01-02T03:04:05Z']
    elif field_type in (None, 'boolean') and name == 'done':
      values = [True]
    elif field_type == 'object':
      values = [seed or {'key': 'value'}]
    else:
      values = SCALARS.get(field_type)
      if values is None:
        raise ValueError(f'Add a response sample for {field_name(path)}: {schema}')
    for value in values:
      yield path, value, value


def response_gaps(spec, case):
  method = case.split()[0]
  stream = case.endswith(' stream')
  http_method, route = ROUTES[method]
  media = 'application/x-ndjson' if stream else 'application/json'

  def reply(request):
    assert (request.method.lower(), request.url.path) == (http_method, route)
    if method in ('chat', 'generate'):
      assert json.loads(request.content)['stream'] is stream
    return http_response

  client = Client('http://ollama.test', transport=httpx.MockTransport(reply))
  call = getattr(client, method)
  args = [] if method == 'list' else ['example']
  kwargs = {'stream': stream} if method in ('chat', 'generate') else {}
  gaps = {}
  try:
    for path, payload, expected in response_field_samples(spec, response_schema(spec, case), seed=SEEDS[method]):
      name = field_name(path)
      if stream:
        empty = {'message': {'role': 'assistant'}} if method == 'chat' else {}
        first = {**empty, 'done': False}
        final = {**empty, 'done': True, 'eval_count': 37}
        if path[0] in ('message', 'response', 'thinking'):
          first.update(payload, done=False)
          part = 0
        else:
          final.update(payload)
          part = 1
        content = ''.join(f'{json.dumps(event)}\n' for event in (first, final))
      else:
        content = json.dumps(payload)
      http_response = httpx.Response(200, content=content, headers={'content-type': media})
      try:
        result = call(*args, **kwargs)
        if stream:
          chunks = list(result)
          assert [chunk.done for chunk in chunks] == [False, True]
          assert chunks[1].eval_count == final['eval_count']
          result = chunks[part]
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
    client.close()
  return gaps


@pytest.fixture(scope='module')
def spec():
  if not (path := os.getenv('OLLAMA_OPENAPI_SPEC')):
    if os.getenv('CI'):
      pytest.fail('Set OLLAMA_OPENAPI_SPEC in CI to the schema pinned in tests/openapi-ref.', pytrace=False)
    pytest.skip('set OLLAMA_OPENAPI_SPEC to run the pinned response-field checks')
  return yaml.safe_load(Path(path).read_bytes())


@pytest.mark.parametrize('case', CASES)
def test_response_fields(spec, case):
  gaps = response_gaps(spec, case)
  known = KNOWN_GAPS[case]
  changes = [f'{field}: {reason}' for field, reason in gaps.items() if known.get(field) != reason]
  changes.extend(f'{field}: remove the resolved exception' for field in known.keys() - gaps.keys())
  if changes:
    pytest.fail(f'{case}\n' + '\n'.join(sorted(changes)), pytrace=False)


@pytest.mark.parametrize('case', ['list', 'generate stream'])
def test_new_response_field_is_reported(spec, case):
  changed = deepcopy(spec)
  response_schema(changed, case)['properties']['example_new_metric'] = {'type': 'integer'}
  assert response_gaps(changed, case)['example_new_metric'] == 'missing'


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
  assert [payload for _, payload, _ in response_field_samples({}, schema, ('field',))] == expected
