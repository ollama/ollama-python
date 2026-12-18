"""Check that the Python SDK preserves response fields documented in Ollama's OpenAPI spec.

To run locally, set OLLAMA_OPENAPI_SPEC to docs/openapi.yaml from the Ollama
commit in tests/openapi-ref, then run pytest tests/test_response_fields.py.
"""

import json
import os
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import reduce
from operator import getitem
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from ollama import AsyncClient, Client

TOKEN = {'token': 'x', 'logprob': -0.5}
LOGPROBS = [{**TOKEN, 'top_logprobs': [TOKEN]}]
SEEDS = {
  'show': {'model_info': {'general.architecture': 'test'}, 'details': {'family': 'test'}, 'thinking': {'values': [False], 'default': False}},
  'list': {'models': []},  # The SDK requires models even when the spec does not.
  'chat': {'done': True, 'message': {'role': 'assistant', 'tool_calls': [{'function': {'name': 'lookup', 'arguments': {'city': 'Paris'}}}]}, 'logprobs': LOGPROBS},
  'generate': {'done': True, 'logprobs': LOGPROBS},
}
ROUTES = {'show': ('post', '/api/show'), 'list': ('get', '/api/tags'), 'chat': ('post', '/api/chat'), 'generate': ('post', '/api/generate')}
CASES = ['show', 'list', 'chat', 'generate', 'chat stream', 'generate stream']
SCALARS = {'string': ['sample'], 'integer': [37, 0], 'number': [-0.5], 'boolean': [True, False], 'null': [None]}

KNOWN_GAPS = {
  'show': {},
  'list': {},
  'chat': {},
  'generate': {},
  'chat stream': {},
  'generate stream': {},
}


def resolve(spec, schema):
  while isinstance(schema, dict) and '$ref' in schema:
    schema = spec['components']['schemas'][schema['$ref'].removeprefix('#/components/schemas/')]
  return schema


def response_schema(spec, case):
  method, path = ROUTES[case.split()[0]]
  media = 'application/x-ndjson' if case.endswith(' stream') else 'application/json'
  return resolve(spec, spec['paths'][path][method]['responses']['200']['content'][media]['schema'])


def field_name(path):
  # ('models', 0, 'size') becomes 'models[].size'.
  return ''.join('[]' if key == 0 else f'.{key}' for key in path).lstrip('.')


@dataclass(frozen=True)
class Difference:
  reason: str
  detail: str = ''


def describe_differences(differences):
  return ' / '.join(sorted({difference.detail or difference.reason for difference in differences}))


# Expected value for a field whose schema has no sample yet.
UNSUPPORTED = object()


def response_field_samples(spec, schema, path=(), seed=None):
  """Yield a field path, a reply containing it, and the value the SDK should expose (UNSUPPORTED if there is no sample)."""
  schema = resolve(spec, schema)
  if schema is False:
    return
  if schema is True:
    yield path, seed, seed
    return
  if {'allOf', 'prefixItems', 'patternProperties'} & schema.keys() or isinstance(schema.get('additionalProperties'), dict):
    yield path, None, UNSUPPORTED
    return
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
    items = schema.get('items')
    if not isinstance(items, dict):
      yield path, None, UNSUPPORTED
      return
    for location, fragment, value in response_field_samples(spec, items, (*path, 0), seed[0] if seed else None):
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
      values = SCALARS.get(field_type, [])
      if not values:
        yield path, None, UNSUPPORTED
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
  gaps = defaultdict(set)
  unchecked = set()
  try:
    for path, payload, expected in response_field_samples(spec, response_schema(spec, case), seed=SEEDS[method]):
      name = field_name(path)
      if expected is UNSUPPORTED:
        gaps[name].add(Difference('unsupported_schema', 'add a response sample for this schema'))
        unchecked.add(name)
        continue
      content = f'{json.dumps(payload)}\n'
      if stream and payload.get('done') is not True:
        content += f'{json.dumps(SEEDS[method])}\n'
      http_response = httpx.Response(200, content=content, headers={'content-type': media})
      try:
        result = call(*args, **kwargs)
        if stream:
          chunks = list(result)
          assert chunks[-1].done is True
          result = chunks[0]
      except ValidationError as exc:
        unchecked.add(name)
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
          gaps[field_name(error['loc'])].add(Difference(f'validation:{error["type"]}'))
        continue

      # JSON mode accounts for SDK representations such as datetime and modelinfo.
      data = result.model_dump(mode='json', by_alias=True, exclude_unset=True)
      try:
        actual = reduce(getitem, path, data)
      except (KeyError, IndexError):
        gaps[name].add(Difference('missing'))
      else:
        if type(actual) is not type(expected) or actual != expected:
          gaps[name].add(Difference('value_mismatch', f'expected {expected!r}, got {actual!r}'))
  finally:
    client.close()
  return gaps, unchecked


def unexpected_fields(spec, case):
  gaps, unchecked = response_gaps(spec, case)
  known = KNOWN_GAPS[case]
  changes = {field: differences for field, differences in gaps.items() if {difference.reason for difference in differences} != {known.get(field)}}
  for field in known.keys() - gaps.keys():
    # An unchecked parent can hide a known gap anywhere below it.
    if not any(not parent or field == parent or field.startswith((f'{parent}.', f'{parent}[')) for parent in unchecked):
      changes[field] = {Difference('resolved_exception', 'remove the resolved exception')}
  return changes


@pytest.fixture(scope='module')
def spec():
  if not (path := os.getenv('OLLAMA_OPENAPI_SPEC')):
    if os.getenv('CI'):
      pytest.fail('Set OLLAMA_OPENAPI_SPEC in CI to the schema pinned in tests/openapi-ref.', pytrace=False)
    pytest.skip('set OLLAMA_OPENAPI_SPEC to run the pinned response-field checks')
  return yaml.safe_load(Path(path).read_bytes())


@pytest.mark.parametrize('case', CASES)
def test_response_fields(spec, case):
  changes = unexpected_fields(spec, case)
  if changes:
    pytest.fail(f'{case}\n' + '\n'.join(f'{field}: {describe_differences(changes[field])}' for field in sorted(changes)), pytrace=False)


@pytest.mark.parametrize('case', ['list', 'generate stream'])
def test_new_response_field_is_reported(spec, case):
  changed = deepcopy(spec)
  response_schema(changed, case)['properties']['example_new_metric'] = {'type': 'integer'}
  assert unexpected_fields(changed, case)['example_new_metric'] == {Difference('missing')}


@pytest.mark.parametrize('case', ['chat stream', 'generate stream'])
def test_streaming_done_enum_does_not_hide_other_gaps(spec, case):
  changed = deepcopy(spec)
  properties = response_schema(changed, case)['properties']
  properties['done']['enum'] = [True, False]
  properties['example_new_metric'] = {'type': 'integer'}
  assert unexpected_fields(changed, case) == {'example_new_metric': {Difference('missing')}}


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


@pytest.mark.anyio
@pytest.mark.parametrize('anyio_backend', ['asyncio'])
@pytest.mark.parametrize(
  'manifests',
  [
    None,
    [
      {'digest': 'sha256:' + 'a' * 64, 'runner': 'ggml', 'format': 'gguf', 'selected': True},
      {'digest': 'sha256:' + 'b' * 64, 'runner': 'mlx', 'format': 'safetensors'},
    ],
  ],
)
async def test_show_manifest_summaries(manifests, anyio_backend):
  payload = {'model_info': {}}
  if manifests is not None:
    payload['manifests'] = manifests

  def reply(request):
    assert request.method == 'POST'
    assert request.url.path == '/api/show'
    assert json.loads(request.content) == {'model': 'example'}
    return httpx.Response(200, json=payload)

  transport = httpx.MockTransport(reply)
  with Client('http://ollama.test', transport=transport) as client:
    sync_result = client.show('example')
  async with AsyncClient('http://ollama.test', transport=transport) as client:
    async_result = await client.show('example')

  for result in (sync_result, async_result):
    if manifests is None:
      assert result.manifests is None
    else:
      assert result.manifests is not None
      assert result.manifests[0].selected is True
      assert result.manifests[1].selected is None
    assert result.model_dump(mode='json', by_alias=True, exclude_unset=True) == payload
