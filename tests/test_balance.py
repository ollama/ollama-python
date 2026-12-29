import inspect
from datetime import datetime, timezone

import httpx
import pytest

import ollama


@pytest.fixture
def anyio_backend():
  return 'asyncio'


@pytest.mark.anyio
@pytest.mark.parametrize('client_type', [ollama.Client, ollama.AsyncClient])
async def test_balance(client_type, monkeypatch):
  monkeypatch.setenv('OLLAMA_API_KEY', 'test-key')
  period = {'from': '2026-02-01T00:00:00Z', 'until': '2026-03-01T00:00:00Z'}
  included = {'balance_usd': 0, 'allowance_usd': 20, 'period': period}

  def handle(request):
    assert request.method == 'GET'
    assert request.url == 'https://ollama.com/api/balance'
    assert request.headers['Authorization'] == 'Bearer test-key'
    assert not request.content
    return httpx.Response(200, json={'included': included, 'purchased': {'balance_usd': 2.75}})

  client = client_type(transport=httpx.MockTransport(handle))
  response = client.balance()
  if inspect.isawaitable(response):
    response = await response
  assert isinstance(response, ollama.BalanceResponse)
  assert response.included.balance_usd == 0
  assert response.included.allowance_usd == 20
  assert response.included.period.from_ == datetime(2026, 2, 1, tzinfo=timezone.utc)
  assert response.included.period.until == datetime(2026, 3, 1, tzinfo=timezone.utc)
  assert response['purchased']['balance_usd'] == 2.75
  assert ollama.BalanceResponse.model_validate(response.model_dump()) == response


def test_legacy_balance():
  session = {'remaining_percent': 0, 'resets_at': '2026-02-01T12:00:00Z'}
  weekly = {'remaining_percent': 87.5, 'resets_at': '2026-02-08T00:00:00Z'}
  response = ollama.BalanceResponse(included={'session': session, 'weekly': weekly}, purchased={'balance_usd': 0})
  assert response.included.session.remaining_percent == 0
  assert response.included.weekly.remaining_percent == 87.5
  assert response.included.weekly.resets_at == datetime(2026, 2, 8, tzinfo=timezone.utc)


@pytest.mark.anyio
@pytest.mark.parametrize('client_type', [ollama.Client, ollama.AsyncClient])
@pytest.mark.parametrize('headers', [{}, {'Authorization': 'Bearer '}])
async def test_balance_requires_auth(client_type, headers, monkeypatch):
  monkeypatch.delenv('OLLAMA_API_KEY', raising=False)
  client = client_type(headers=headers, transport=httpx.MockTransport(lambda request: pytest.fail('unexpected request')))
  with pytest.raises(ValueError, match='Bearer token'):
    response = client.balance()
    if inspect.isawaitable(response):
      await response


def test_balance_auth_error(monkeypatch):
  monkeypatch.setenv('OLLAMA_API_KEY', 'env-key')

  def handle(request):
    assert request.headers['Authorization'] == 'Bearer explicit-key'
    return httpx.Response(401, json={'error': 'Invalid credentials'})

  with ollama.Client(headers={'Authorization': 'Bearer explicit-key'}, transport=httpx.MockTransport(handle)) as client:
    with pytest.raises(ollama.ResponseError, match='Invalid credentials') as exc:
      client.balance()
    assert exc.value.status_code == 401
