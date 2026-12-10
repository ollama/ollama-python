"""Print a Markdown report of SDK response differences against a new Ollama schema, or nothing if there are none."""

import re
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError
from test_response_fields import CASES, field_name, unexpected_fields

MAX_LISTED = 30


def drift_report(latest):
  issues = []
  for case in CASES:
    try:
      changes = unexpected_fields(latest, case)
    except ValidationError as exc:
      changes = {field_name(error['loc']): error['type'] for error in exc.errors()}
    issues.extend((case, field, reason) for field, reason in changes.items())
  if not issues:
    return ''

  details = []
  for case, field, reason in sorted(issues):
    # Field names and reasons come from the upstream spec, so keep them from breaking out of the Markdown.
    label = re.sub(r'[^A-Za-z0-9_.\[\]-]', '?', field)[:120] or '(response)'
    detail = reason.replace('`', "'").replace('\n', ' ')[:180]
    details.append(f'- {case} `{label}` — `{detail}`')
  print('\n'.join(details), file=sys.stderr)

  report = 'The synchronous Python client differs from the latest Ollama spec:\n\n' + '\n'.join(details[:MAX_LISTED]) + '\n'
  if len(details) > MAX_LISTED:
    report += f'\nThe workflow log lists all {len(details)} differences.\n'
  return report


if __name__ == '__main__':
  print(drift_report(yaml.safe_load(Path(sys.argv[1]).read_bytes())), end='')
