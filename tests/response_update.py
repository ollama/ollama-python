"""Report SDK response differences against a new Ollama schema."""

import json
import re
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError
from test_response_fields import CASES, UnsupportedResponseSchemaError, field_name, response_schema, unexpected_fields


def plan_update(latest):
  issues = []
  for case in CASES:
    try:
      changes = unexpected_fields(latest, case)
    except UnsupportedResponseSchemaError as exc:
      print(exc, file=sys.stderr)
      changes = {exc.field: 'the schema needs a response sample'}
    except ValidationError as exc:
      changes = {field_name(error['loc']): error['type'] for error in exc.errors()}
    except (AssertionError, KeyError, IndexError, TypeError, ValueError) as exc:
      print(f'{case}: {exc}', file=sys.stderr)
      changes = {'': f'could not replay the response ({type(exc).__name__})'}
    issues.extend((case, field, reason) for field, reason in changes.items())

  if not issues:
    return {'kind': 'quiet', 'title': 'tests: refresh the response schema pin', 'body': 'The synchronous Python client passes the response-field checks against this Ollama revision.'}

  details = []
  questions = set()
  for case, field, reason in sorted(issues):
    method = case.split()[0]
    label = re.sub(r'[^A-Za-z0-9_.\[\]-]', '?', field)[:120] or '(response)'
    detail = reason.replace('`', "'").replace('\n', ' ')[:180]
    details.append(f'- {case} `{label}` — `{detail}`')
    if field and reason == 'missing':
      prop = response_schema(latest, case).get('properties', {}).get(field, {})
      if prop.get('type') == 'string' and prop.get('format') == 'date-time':
        questions.add(f'Should `{method}().{label}` return `str` or `datetime`?')
  print('\n'.join(details), file=sys.stderr)
  body = 'The synchronous Python client has the following differences from the proposed Ollama spec.\n\n' + '\n'.join(details[:30])
  if len(details) > 30:
    body += f'\n\nThe check run lists all {len(details)} differences.'
  if questions:
    body += '\n\n' + '\n'.join(sorted(questions)[:5])
  body += '\n\nResolve the reported differences before merging this pin update.'
  fields = {(case.split()[0], field) for case, field, _ in issues}
  title = 'tests: review response field changes'
  if len(fields) == 1:
    method, field = fields.pop()
    if re.fullmatch('[a-z][a-z0-9_]{0,48}', field):
      title = f'tests: review {field} on {method} responses'
  return {'kind': 'draft', 'title': title, 'body': body}


if __name__ == '__main__':
  latest = yaml.safe_load(Path(sys.argv[1]).read_bytes())
  print(json.dumps(plan_update(latest)))
