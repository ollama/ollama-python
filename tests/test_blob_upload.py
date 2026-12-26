import httpx
import pytest

from ollama import AsyncClient, Client


@pytest.fixture
def anyio_backend():
  return 'asyncio'


@pytest.mark.anyio
@pytest.mark.parametrize('client_type', [Client, AsyncClient])
async def test_blob_content_type(client_type, tmp_path):
  blob = tmp_path / 'model.bin'
  blob.write_bytes(b'\x00\xffGGUF')

  requests = []

  def handle(request):
    requests.append(request)
    if request.url.path.startswith('/api/blobs/'):
      return httpx.Response(201)
    return httpx.Response(200, json={'done': True})

  client = client_type(host='http://sdk.test', transport=httpx.MockTransport(handle))
  if isinstance(client, AsyncClient):
    async with client:
      await client.create_blob(blob)
      await client.generate('dummy')
  else:
    with client:
      client.create_blob(blob)
      client.generate('dummy')

  upload, generate = requests
  assert upload.headers['content-type'] == 'application/octet-stream'
  assert upload.content == blob.read_bytes()
  assert generate.headers['content-type'] == 'application/json'
