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


def test_supported_field_stays_quiet(latest):
  response_schema(latest, 'generate stream')['properties']['image'] = {'type': 'string'}
  assert response_update.plan_update(latest)['kind'] == 'quiet'


def test_missing_counter_is_reported_for_both_generate_responses(latest):
  for case in ('generate', 'generate stream'):
    response_schema(latest, case)['properties']['draft_eval_count'] = {'type': 'integer', 'description': 'Draft tokens evaluated'}
  plan = response_update.plan_update(latest)
  assert plan['kind'] == 'draft'
  assert 'generate `draft_eval_count` — `missing`' in plan['body']
  assert 'generate stream `draft_eval_count` — `missing`' in plan['body']


@pytest.mark.parametrize('schema', [{'type': 'string'}, {'type': 'string', 'format': 'date-time'}])
def test_draft_asks_about_explicit_timestamps(latest, schema):
  response_schema(latest, 'generate stream')['properties']['finished_at'] = schema
  plan = response_update.plan_update(latest)
  assert plan['kind'] == 'draft'
  assert 'finished_at' in plan['body'] and 'missing' in plan['body']
  assert ('Should `generate().finished_at` return `str` or `datetime`?' in plan['body']) == (schema.get('format') == 'date-time')


@pytest.mark.parametrize('schema', [{'allOf': [{'type': 'object'}]}, {'type': 'object', 'additionalProperties': {'type': 'integer'}}])
def test_unknown_schema_names_the_field_in_the_draft(latest, schema):
  response_schema(latest, 'generate')['properties']['metadata'] = schema
  plan = response_update.plan_update(latest)
  assert plan['kind'] == 'draft' and '`metadata`' in plan['body'] and 'needs a response sample' in plan['body']


def test_draft_lists_multiple_gaps(latest):
  props = response_schema(latest, 'generate')['properties']
  props['one_count'] = {'type': 'integer'}
  props['description'] = {'type': 'string'}
  plan = response_update.plan_update(latest)
  assert plan['kind'] == 'draft'
  assert '`one_count` — `missing`' in plan['body']
  assert '`description` — `missing`' in plan['body']
