import pytest
import response_update
from test_response_fields import KNOWN_GAPS, response_schema


@pytest.fixture
def latest(monkeypatch):
  cases = ['generate', 'generate stream']
  monkeypatch.setattr(response_update, 'CASES', cases)
  for case in cases:
    monkeypatch.setitem(KNOWN_GAPS, case, {})
  content = {media: {'schema': {'type': 'object', 'properties': {'response': {'type': 'string'}}}} for media in ('application/json', 'application/x-ndjson')}
  return {'paths': {'/api/generate': {'post': {'responses': {'200': {'content': content}}}}}}


def test_supported_field_reports_nothing(latest):
  response_schema(latest, 'generate stream')['properties']['image'] = {'type': 'string'}
  assert response_update.drift_report(latest) == ''


def test_recursive_schema_does_not_hide_sibling_fields(latest):
  ref = {'$ref': '#/components/schemas/Node'}
  node = {'type': 'object', 'properties': {'children': {'type': 'array', 'items': ref}, 'label': {'type': 'string'}}}
  latest['components'] = {'schemas': {'Node': node}}
  props = response_schema(latest, 'generate')['properties']
  props.update(left=ref, right=ref, token_count={'type': 'integer'})

  report = response_update.drift_report(latest)
  for name in ('left', 'right'):
    assert f'`{name}.children[]` — `add a response sample for this schema`' in report
    assert f'`{name}.label` — `missing`' in report
  assert '`token_count` — `missing`' in report


def test_circular_aliases_are_reported_as_unsupported(latest):
  first = {'$ref': '#/components/schemas/First'}
  second = {'$ref': '#/components/schemas/Second'}
  latest['components'] = {'schemas': {'First': second, 'Second': first}}
  response_schema(latest, 'generate')['properties']['metadata'] = first
  assert '`metadata` — `add a response sample for this schema`' in response_update.drift_report(latest)


def test_missing_counter_is_reported_for_both_generate_responses(latest):
  for case in ('generate', 'generate stream'):
    response_schema(latest, case)['properties']['draft_eval_count'] = {'type': 'integer', 'description': 'Draft tokens evaluated'}
  report = response_update.drift_report(latest)
  assert '- generate `draft_eval_count` — `missing`' in report
  assert '- generate stream `draft_eval_count` — `missing`' in report


@pytest.mark.parametrize(
  'schema',
  [{'allOf': [{'type': 'object'}]}, {'type': 'object', 'additionalProperties': {'type': 'integer'}}, {'type': 'array'}, {'type': 'array', 'items': True}],
)
def test_unknown_schema_does_not_hide_other_gaps(latest, schema):
  props = response_schema(latest, 'generate')['properties']
  props['metadata'] = schema
  props['one_count'] = {'type': 'integer'}
  report = response_update.drift_report(latest)
  assert '`metadata` — `add a response sample for this schema`' in report
  assert '`one_count` — `missing`' in report


@pytest.mark.parametrize(
  'schema',
  [
    {'anyOf': [False, {'type': 'string'}]},
    True,
    {'anyOf': [{'$ref': '#/components/schemas/Disabled'}, {'type': 'string'}]},
  ],
)
def test_boolean_schema_does_not_hide_other_gaps(latest, schema):
  latest['components'] = {'schemas': {'Disabled': False}}
  props = response_schema(latest, 'generate')['properties']
  props['metadata'] = schema
  props['one_count'] = {'type': 'integer'}
  report = response_update.drift_report(latest)
  assert '`metadata` — `missing`' in report
  assert '`one_count` — `missing`' in report


def test_nested_validation_errors_do_not_hide_other_gaps(latest, monkeypatch):
  monkeypatch.setitem(KNOWN_GAPS, 'generate', {'logprobs[].bytes[]': 'missing'})
  props = response_schema(latest, 'generate')['properties']
  props['first_count'] = {'type': 'integer'}
  props['logprobs'] = {'type': 'array', 'items': {'enum': [{}]}}
  props['last_count'] = {'type': 'integer'}
  report = response_update.drift_report(latest)
  assert '`first_count` — `missing`' in report
  assert '`logprobs[].token` — `validation:missing`' in report
  assert '`logprobs[].logprob` — `validation:missing`' in report
  assert '`last_count` — `missing`' in report
  assert 'remove the resolved exception' not in report


def test_long_reports_are_truncated(latest):
  props = response_schema(latest, 'generate')['properties']
  for i in range(response_update.MAX_LISTED + 5):
    props[f'count_{i:02}'] = {'type': 'integer'}
  report = response_update.drift_report(latest)
  assert sum(line.startswith('- ') for line in report.splitlines()) == response_update.MAX_LISTED
  assert f'lists all {response_update.MAX_LISTED + 5} differences' in report


def test_fingerprint_changes_for_differences_beyond_the_display_limit(latest):
  props = response_schema(latest, 'generate')['properties']
  for i in range(response_update.MAX_LISTED):
    props[f'count_{i:02}'] = {'type': 'integer'}
  props['tail_a'] = {'type': 'integer'}
  first_text, first_fingerprint = response_update.drift_report(latest).rsplit('\n\n', 1)
  props['tail_b'] = props.pop('tail_a')
  second_text, second_fingerprint = response_update.drift_report(latest).rsplit('\n\n', 1)
  assert first_text == second_text
  assert first_fingerprint != second_fingerprint


def test_fingerprint_uses_stable_reasons(latest):
  props = response_schema(latest, 'generate')['properties']
  props['done'] = {'enum': [1]}
  first_text, first_fingerprint = response_update.drift_report(latest).rsplit('\n\n', 1)
  props['done']['enum'] = ['yes']
  second_text, second_fingerprint = response_update.drift_report(latest).rsplit('\n\n', 1)
  assert first_text != second_text
  assert first_fingerprint == second_fingerprint

  props['done']['enum'] = ['invalid']
  _, third_fingerprint = response_update.drift_report(latest).rsplit('\n\n', 1)
  assert first_fingerprint != third_fingerprint


def test_field_names_cannot_break_markdown(latest):
  response_schema(latest, 'generate')['properties']['a`b\n[x](y)'] = {'type': 'integer'}
  assert '`a?b?[x]?y?`' in response_update.drift_report(latest)
