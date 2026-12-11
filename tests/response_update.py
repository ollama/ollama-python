"""Print a Markdown report of SDK response differences against a new Ollama schema, or nothing if there are none."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

import yaml
from test_response_fields import CASES, describe_differences, unexpected_fields

MAX_LISTED = 30


def drift_report(latest):
  issues = {}
  for case in CASES:
    issues.update(((case, field), differences) for field, differences in unexpected_fields(latest, case).items())
  if not issues:
    return ''

  details = []
  findings = []
  for (case, field), differences in sorted(issues.items()):
    findings.extend((case, field, reason) for reason in sorted({difference.reason for difference in differences}))
    # Field names and reasons come from the upstream spec, so keep them from breaking out of the Markdown.
    label = re.sub(r'[^A-Za-z0-9_.\[\]-]', '?', field)[:120] or '(response)'
    detail = describe_differences(differences).replace('`', "'").replace('\n', ' ')[:180]
    details.append(f'- {case} `{label}` — `{detail}`')
  print('\n'.join(details), file=sys.stderr)

  report = 'The synchronous Python client differs from the latest Ollama spec:\n\n' + '\n'.join(details[:MAX_LISTED]) + '\n'
  if len(details) > MAX_LISTED:
    report += f'\nThe workflow log lists all {len(details)} differences.\n'
  fingerprint = sha256(json.dumps(findings).encode()).hexdigest()
  return f'{report}\n<!-- sdk-response-drift: {fingerprint} -->\n'


if __name__ == '__main__':
  print(drift_report(yaml.safe_load(Path(sys.argv[1]).read_bytes())), end='')
