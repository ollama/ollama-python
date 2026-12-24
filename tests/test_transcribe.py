import asyncio
from email import policy
from email.parser import BytesParser

import httpx
import pytest

import ollama
from ollama import AsyncClient, Client, ResponseError, TranscriptionResponse


def capture_parts(request: httpx.Request):
  assert request.method == 'POST'
  assert request.url.path == '/v1/audio/transcriptions'
  content_type = request.headers['content-type']
  assert content_type.startswith('multipart/form-data; boundary=')
  message = BytesParser(policy=policy.default).parsebytes(f'Content-Type: {content_type}\r\n\r\n'.encode() + request.read())
  assert message.is_multipart()
  return {part.get_param('name', header='content-disposition'): part for part in message.iter_parts()}


def test_transcribe_sends_audio_and_returns_text(tmp_path):
  path = tmp_path / 'local-recording.wav'
  path.write_bytes(b'synthetic fixture bytes')

  def respond(request):
    parts = capture_parts(request)
    assert set(parts) == {'model', 'response_format', 'file'}
    assert parts['model'].get_payload(decode=True) == b'audio-model'
    assert parts['response_format'].get_payload(decode=True) == b'json'
    assert parts['file'].get_filename() == 'local-recording.wav'
    assert parts['file'].get_payload(decode=True) == b'synthetic fixture bytes'
    return httpx.Response(200, json={'text': 'Olá'})

  with Client(host='http://ollama.test', transport=httpx.MockTransport(respond)) as client:
    response = client.transcribe('audio-model', path)
  assert isinstance(response, TranscriptionResponse)
  assert response.text == 'Olá'
  assert response.segments is None
  assert callable(ollama.transcribe)


def test_async_transcribe_returns_typed_timestamps(tmp_path):
  path = tmp_path / 'meeting.wav'
  path.write_bytes(b'synthetic fixture bytes')

  async def respond(request):
    await request.aread()
    parts = capture_parts(request)
    assert parts['language'].get_payload(decode=True) == b'pt'
    assert parts['prompt'].get_payload(decode=True).decode() == 'Nomes: João'
    assert parts['response_format'].get_payload(decode=True) == b'verbose_json'
    assert parts['file'].get_payload(decode=True) == b'synthetic fixture bytes'
    return httpx.Response(200, json={'text': 'Olá', 'duration': 3, 'language': 'pt', 'task': 'transcribe', 'segments': [{'id': 0, 'start': 0.5, 'end': 2.25, 'text': 'Olá'}]})

  async def run():
    async with AsyncClient(host='http://ollama.test', transport=httpx.MockTransport(respond)) as client:
      return await client.transcribe('audio-model', path, language='pt', prompt='Nomes: João', timestamps=True)

  response = asyncio.run(run())
  assert response.text == 'Olá'
  assert response.duration == 3
  assert response.segments[0].start == 0.5
  assert response.segments[0].end == 2.25


def test_transcription_keeps_http_errors(tmp_path):
  path = tmp_path / 'recording.wav'
  path.touch()
  transport = httpx.MockTransport(lambda request: httpx.Response(400, json={'error': {'message': 'audio file is empty'}}))
  with Client(host='http://ollama.test', transport=transport) as client, pytest.raises(ResponseError, match='audio file is empty') as error:
    client.transcribe('audio-model', path)
  assert error.value.status_code == 400
