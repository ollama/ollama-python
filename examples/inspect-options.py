"""Compare Modelfile parameters with the options sent for one chat request.

The server may supply additional defaults that aren't visible to the client.
"""

import json

import httpx

from ollama import Client, Options


def print_options(request: httpx.Request) -> None:
  if request.url.path.endswith('/api/chat'):
    # Print only the serialized options, without exposing messages or headers.
    print('Request options:', json.loads(request.content).get('options', {}))


model = 'gemma4'
with Client(event_hooks={'request': [print_options]}) as client:
  print('Modelfile parameters:', client.show(model).parameters or '(none)')
  response = client.chat(
    model=model,
    messages=[{'role': 'user', 'content': 'Why is the sky blue?'}],
    options=Options(temperature=0, seed=42),
  )
  print(response.message.content)
