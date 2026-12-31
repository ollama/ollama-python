import json

import httpx
import pytest

from ollama import AsyncClient, Client


@pytest.fixture
def anyio_backend():
  return 'asyncio'


@pytest.mark.anyio
@pytest.mark.parametrize('client_type', [Client, AsyncClient])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('kwargs', [{}, {'tools': None}, {'tools': []}, {'tools': [{'type': 'function', 'function': {'name': 'lookup'}}]}], ids=['omitted', 'none', 'empty', 'populated'])
async def test_chat_tools_on_wire(client_type, stream, kwargs):
  messages = [{'role': 'user', 'content': 'Hi'}]

  def handle(request):
    assert request.url.path == '/api/chat'
    body = json.loads(request.content)
    assert body['messages'] == messages
    assert body['stream'] is stream
    if kwargs.get('tools'):
      assert body['tools'] == kwargs['tools']
    else:
      assert 'tools' not in body
    return httpx.Response(200, json={'message': {'role': 'assistant', 'content': 'OK'}, 'done': True})

  transport = httpx.MockTransport(handle)
  if client_type is AsyncClient:
    async with AsyncClient('http://ollama.test', transport=transport) as client:
      response = await client.chat('dummy', messages=messages, stream=stream, **kwargs)
      replies = [chunk async for chunk in response] if stream else [response]
  else:
    with Client('http://ollama.test', transport=transport) as client:
      response = client.chat('dummy', messages=messages, stream=stream, **kwargs)
      replies = list(response) if stream else [response]
  assert [reply.message.content for reply in replies] == ['OK']
