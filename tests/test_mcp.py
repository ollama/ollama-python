import base64
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType

import httpx
import pytest

import ollama
from ollama.mcp import MCPAuthError, MCPClient

pytest.importorskip('mcp')
httpx2 = pytest.importorskip('httpx2')
mcp_errors = pytest.importorskip('mcp.shared.exceptions')

pytestmark = pytest.mark.anyio

TOKEN = 'test-token-123'


@pytest.fixture
def anyio_backend():
  return 'asyncio'


class FakeMCP:
  """Minimal Streamable HTTP MCP endpoint backed by a real local HTTP server."""

  def __init__(self, *, mode='ok', redirect_to=None, tool_pages: dict | None = None, call_result=None, call_error=None):
    self.mode = mode
    self.redirect_to = redirect_to
    self.tool_pages = tool_pages
    self.call_result = call_result
    self.call_error = call_error
    self.requests = []
    self.sessions = []
    self._server = ThreadingHTTPServer(('127.0.0.1', 0), self._handler())
    self._thread = threading.Thread(target=self._server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    self._thread.start()

  @property
  def url(self):
    return f'http://127.0.0.1:{self._server.server_port}/mcp'

  @property
  def methods(self):
    return [r['method'] for r in self.requests if r['http'] == 'POST' and r['method']]

  def close(self):
    self._server.shutdown()
    self._server.server_close()
    self._thread.join(timeout=5)

  def _handler(self):
    fake = self

    class Handler(BaseHTTPRequestHandler):
      protocol_version = 'HTTP/1.1'

      def log_message(self, *args):
        pass

      def _reply(self, status, body=b'', content_type='application/json', headers=None):
        self.send_response(status)
        if content_type:
          self.send_header('content-type', content_type)
        self.send_header('content-length', str(len(body)))
        for name, value in (headers or {}).items():
          self.send_header(name, value)
        self.end_headers()
        if body:
          self.wfile.write(body)

      def _record(self, http_method, message=None):
        fake.requests.append(
          {
            'http': http_method,
            'path': self.path,
            'authorization': self.headers.get('authorization'),
            'method': message.get('method') if isinstance(message, dict) else None,
            'message': message,
          }
        )

      def do_POST(self):
        length = int(self.headers.get('content-length') or 0)
        raw = self.rfile.read(length)
        message = json.loads(raw) if raw else {}
        self._record('POST', message)

        if fake.mode == 'redirect':
          self._reply(307, b'', content_type=None, headers={'location': fake.redirect_to})
          return
        if fake.mode == 'unauthorized':
          self._reply(401, b'{"error":"unauthorized"}')
          return
        if fake.mode == 'forbidden':
          self._reply(403, b'{"error":"forbidden"}')
          return
        if fake.mode == 'html':
          self._reply(200, b'<html>not mcp</html>', content_type='text/html')
          return
        if fake.mode == 'jsonrpc_error':
          body = json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'error': {'code': -32601, 'message': 'nope'}}).encode()
          self._reply(200, body)
          return

        if message.get('method') == 'initialize':
          session_id = f'session-{len(fake.sessions) + 1}'
          fake.sessions.append(session_id)
          result = {
            'protocolVersion': message['params']['protocolVersion'],
            'capabilities': {},
            'serverInfo': {'name': 'fake', 'version': '1.0'},
          }
          body = json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result}).encode()
          self._reply(200, body, headers={'mcp-session-id': session_id})
          return

        if message.get('method') == 'tools/list':
          pages = fake.tool_pages
          if pages is None:
            body = json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': {'tools': []}}).encode()
            self._reply(200, body)
            return
          cursor = (message.get('params') or {}).get('cursor')
          result = pages.get(cursor)
          if result is None:
            error = {'code': -32602, 'message': f'unknown cursor {cursor!r}'}
            body = json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'error': error}).encode()
          else:
            body = json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result}).encode()
          self._reply(200, body)
          return

        if message.get('method') == 'tools/call':
          payload = {'error': fake.call_error} if fake.call_error is not None else {'result': fake.call_result}
          body = json.dumps({'jsonrpc': '2.0', 'id': message['id'], **payload}).encode()
          self._reply(200, body)
          return

        self._reply(202, b'')

      def do_GET(self):
        self._record('GET')
        self._reply(405, b'')

      def do_DELETE(self):
        self._record('DELETE')
        self._reply(200, b'')

    return Handler


@pytest.fixture
def fake_mcp():
  servers = []

  def factory(**kwargs):
    server = FakeMCP(**kwargs)
    servers.append(server)
    return server

  yield factory
  for server in servers:
    server.close()


def track_http_clients(monkeypatch):
  created = []
  original = httpx2.AsyncClient.__init__

  def init(self, *args, **kwargs):
    original(self, *args, **kwargs)
    created.append(self)

  monkeypatch.setattr(httpx2.AsyncClient, '__init__', init)
  return created


def unused_local_url():
  with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
  return f'http://127.0.0.1:{port}/mcp'


class RaisingSession:
  def __init__(self, exc):
    self.exc = exc

  async def __aenter__(self):
    raise self.exc

  async def __aexit__(self, *args):
    return False


def make_group(*errors):
  try:
    return ExceptionGroup('group', list(errors))
  except NameError:
    from exceptiongroup import ExceptionGroup as Backport

    return Backport('group', list(errors))


def test_only_custom_exception_is_auth_error():
  import ollama.mcp as mcp_module

  assert issubclass(MCPAuthError, Exception)
  assert mcp_module.__all__ == ['MCPAuthError', 'MCPClient']
  for name in ('MCPError', 'MCPConnectionError', 'MCPProtocolError', 'check_token', '_flatten', '_classify'):
    assert not hasattr(mcp_module, name)


def test_auth_error_exposes_status():
  error = MCPAuthError('denied', status=403)
  assert error.status == 403
  assert str(error) == 'denied'


@pytest.mark.parametrize('url', ['https://example.com/mcp', 'http://127.0.0.1:8080/mcp', 'http://localhost:8080/mcp', 'http://[::1]:8080/mcp', 'http://127.0.0.2/mcp'])
def test_client_accepts_https_or_loopback_http(url):
  assert MCPClient(url).url == url


@pytest.mark.parametrize(
  'url',
  [
    'http://example.com/mcp',
    'http://192.168.1.5/mcp',
    'http://localhost.evil.com/mcp',
    'http://127.0.0.1.evil.com/mcp',
    'ftp://127.0.0.1/mcp',
    'http://user:pass@127.0.0.1/mcp',
    'http:///mcp',
    'not-a-url',
    '',
    '   ',
  ],
)
def test_client_rejects_unsafe_url(url):
  with pytest.raises(ValueError):
    MCPClient(url)


@pytest.mark.parametrize('token', ['bad token', ' leading', 'trailing ', 'tab\tchar', 'newline\n', 'Bearer abc', 'semi;colon', ''])
def test_client_rejects_malformed_token(token):
  with pytest.raises(ValueError):
    MCPClient('http://127.0.0.1:1/mcp', token)


@pytest.mark.parametrize('token', [None, '', '   ', 'has space', 'tab\tchar', 'newline\n', 'Bearer abc', 'semi;colon', ' token ', 123])
async def test_check_token_rejects_missing_or_malformed_token(fake_mcp, token):
  server = fake_mcp()
  with pytest.raises(ValueError):
    client = MCPClient(server.url, token)
    await client.check_token()
  assert server.requests == []


async def test_check_token_requires_token_before_network(fake_mcp):
  server = fake_mcp()
  client = MCPClient(server.url)
  with pytest.raises(ValueError, match='token'):
    await client.check_token()
  assert server.requests == []


async def test_client_connects_with_bearer_token_and_terminates_session(fake_mcp):
  server = fake_mcp()
  async with MCPClient(server.url, TOKEN) as client:
    assert client.initialize_result.server_info.name == 'fake'
    assert client.session is not None
  assert server.methods[0] == 'initialize'
  assert server.methods.count('initialize') == 1
  assert 'notifications/initialized' in server.methods
  assert 'tools/list' not in server.methods
  assert all(r['authorization'] == f'Bearer {TOKEN}' for r in server.requests)
  assert any(r['http'] == 'DELETE' for r in server.requests)


async def test_client_without_token_sends_no_authorization(fake_mcp):
  server = fake_mcp()
  async with MCPClient(server.url) as client:
    assert client.initialize_result.protocol_version
  assert server.requests
  assert all(r['authorization'] is None for r in server.requests)


async def test_client_rejects_reentry_while_connected(fake_mcp):
  server = fake_mcp()
  async with MCPClient(server.url, TOKEN) as client:
    with pytest.raises(RuntimeError):
      async with client:
        pass


async def test_client_can_reconnect_after_exit(fake_mcp):
  server = fake_mcp()
  client = MCPClient(server.url, TOKEN)
  async with client:
    pass
  async with client:
    pass
  assert server.methods.count('initialize') == 2


async def test_client_closes_http_client_on_exit(fake_mcp, monkeypatch):
  created = track_http_clients(monkeypatch)
  server = fake_mcp()
  async with MCPClient(server.url, TOKEN):
    assert len(created) == 1
    assert not created[0].is_closed
  assert created[0].is_closed


async def test_client_closes_http_client_on_failure(fake_mcp, monkeypatch):
  created = track_http_clients(monkeypatch)
  server = fake_mcp(mode='unauthorized')
  client = MCPClient(server.url, TOKEN)
  with pytest.raises(MCPAuthError):
    async with client:
      pytest.fail('should not connect')
  assert len(created) == 1
  assert created[0].is_closed
  assert client.session is None


async def test_check_token_succeeds_without_tools(fake_mcp):
  server = fake_mcp()
  client = MCPClient(server.url, TOKEN)
  assert await client.check_token() is None
  assert server.methods[0] == 'initialize'
  assert 'tools/list' not in server.methods
  assert not any(method.startswith('tools/') for method in server.methods)
  assert all(r['authorization'] == f'Bearer {TOKEN}' for r in server.requests)
  assert client.session is None
  assert client.initialize_result is None


async def test_check_token_uses_fresh_context_each_call(fake_mcp):
  server = fake_mcp()
  client = MCPClient(server.url, TOKEN)
  await client.check_token()
  await client.check_token()
  assert server.methods.count('initialize') == 2
  assert len(server.sessions) == 2
  assert sum(1 for r in server.requests if r['http'] == 'DELETE') == 2


async def test_client_reusable_after_check_token(fake_mcp):
  server = fake_mcp()
  client = MCPClient(server.url, TOKEN)
  await client.check_token()
  async with client as connected:
    assert connected is client
    assert connected.initialize_result.server_info.name == 'fake'
  assert server.methods.count('initialize') == 2
  assert sum(1 for r in server.requests if r['http'] == 'DELETE') == 2


async def test_check_token_rejects_reentry_while_connected(fake_mcp):
  server = fake_mcp()
  async with MCPClient(server.url, TOKEN) as client:
    with pytest.raises(RuntimeError):
      await client.check_token()


async def test_check_token_closes_http_client(fake_mcp, monkeypatch):
  created = track_http_clients(monkeypatch)
  server = fake_mcp()
  client = MCPClient(server.url, TOKEN)
  await client.check_token()
  assert created
  assert all(client.is_closed for client in created)


async def test_check_token_closes_http_client_on_failure(fake_mcp, monkeypatch):
  created = track_http_clients(monkeypatch)
  server = fake_mcp(mode='unauthorized')
  client = MCPClient(server.url, TOKEN)
  with pytest.raises(MCPAuthError):
    await client.check_token()
  assert created
  assert all(client.is_closed for client in created)


@pytest.mark.parametrize(('mode', 'status'), [('unauthorized', 401), ('forbidden', 403)])
async def test_check_token_reports_auth_failure(fake_mcp, mode, status):
  server = fake_mcp(mode=mode)
  client = MCPClient(server.url, TOKEN)
  with pytest.raises(MCPAuthError) as excinfo:
    await client.check_token()
  assert excinfo.value.status == status
  assert TOKEN not in str(excinfo.value)


async def test_check_token_reports_transport_failure():
  client = MCPClient(unused_local_url(), TOKEN)
  with pytest.raises(httpx2.ConnectError):
    await client.check_token()


@pytest.mark.parametrize('mode', ['html', 'jsonrpc_error'])
async def test_check_token_reports_protocol_failure(fake_mcp, mode):
  server = fake_mcp(mode=mode)
  client = MCPClient(server.url, TOKEN)
  with pytest.raises(mcp_errors.MCPError):
    await client.check_token()


async def test_check_token_does_not_follow_cross_origin_redirect(fake_mcp):
  target = fake_mcp()
  source = fake_mcp(mode='redirect', redirect_to=target.url)
  client = MCPClient(source.url, TOKEN)
  with pytest.raises(mcp_errors.MCPError):
    await client.check_token()
  assert target.requests == []


async def test_client_does_not_follow_cross_origin_redirect(fake_mcp):
  target = fake_mcp()
  source = fake_mcp(mode='redirect', redirect_to=target.url)
  with pytest.raises(mcp_errors.MCPError):
    async with MCPClient(source.url, TOKEN):
      pytest.fail('should not connect')
  assert target.requests == []


@pytest.mark.parametrize(('mode', 'status'), [('unauthorized', 401), ('forbidden', 403)])
async def test_client_reports_auth_failure(fake_mcp, mode, status):
  server = fake_mcp(mode=mode)
  with pytest.raises(MCPAuthError) as excinfo:
    async with MCPClient(server.url, TOKEN):
      pytest.fail('should not connect')
  assert excinfo.value.status == status
  assert TOKEN not in str(excinfo.value)


async def test_single_nested_exception_groups_are_unwrapped(fake_mcp, monkeypatch):
  server = fake_mcp()
  inner = mcp_errors.MCPError(code=-32601, message='nope')
  exc = make_group(make_group(inner))
  monkeypatch.setattr('ollama.mcp._session', lambda *args, **kwargs: RaisingSession(exc))
  with pytest.raises(mcp_errors.MCPError) as excinfo:
    async with MCPClient(server.url, TOKEN):
      pytest.fail('should not connect')
  assert excinfo.value is inner
  assert server.requests == []


async def test_multiple_causes_in_exception_group_are_preserved(fake_mcp, monkeypatch):
  server = fake_mcp()
  first = ValueError('first')
  second = RuntimeError('second')
  exc = make_group(first, second)
  monkeypatch.setattr('ollama.mcp._session', lambda *args, **kwargs: RaisingSession(exc))
  with pytest.raises(type(exc)) as excinfo:
    async with MCPClient(server.url, TOKEN):
      pytest.fail('should not connect')
  assert excinfo.value is exc
  assert excinfo.value.exceptions == (first, second)


async def test_missing_extra_raises_import_error(monkeypatch):
  import sys

  for name in ('mcp', 'mcp.client', 'mcp.client.session', 'mcp.client.streamable_http'):
    monkeypatch.setitem(sys.modules, name, None)
  with pytest.raises(ImportError, match=r'ollama\[mcp\]'):
    async with MCPClient('http://127.0.0.1:1/mcp', TOKEN):
      pass
  client = MCPClient('http://127.0.0.1:1/mcp', TOKEN)
  with pytest.raises(ImportError, match=r'ollama\[mcp\]'):
    await client.check_token()


WEATHER_SCHEMA = {
  'type': 'object',
  'properties': {
    'city': {'type': 'string', 'description': 'City name'},
    'days': {'type': 'integer', 'description': 'Forecast days'},
  },
  'required': ['city'],
}


def tool_page(names, *, next_cursor=None, schema=WEATHER_SCHEMA):
  result = {
    'tools': [{'name': name, 'description': f'{name} description', 'inputSchema': schema} for name in names],
  }
  if next_cursor is not None:
    result['nextCursor'] = next_cursor
  return result


async def test_list_tools_requires_active_session(fake_mcp):
  server = fake_mcp(tool_pages={None: tool_page(['weather'])})
  client = MCPClient(server.url, TOKEN)
  with pytest.raises(RuntimeError, match='not connected'):
    await client.list_tools()
  async with client:
    await client.list_tools()
  with pytest.raises(RuntimeError, match='not connected'):
    await client.list_tools()
  assert server.methods.count('tools/list') == 1


def test_convert_tool_maps_mcp_fields_to_ollama_tool():
  from mcp import types

  mcp_tool = types.Tool(name='weather', description='Get weather', inputSchema=WEATHER_SCHEMA)
  assert not hasattr(mcp_tool, 'inputSchema')
  tool = MCPClient._convert_tool(mcp_tool)
  assert isinstance(tool, ollama.Tool)
  assert tool.type == 'function'
  assert tool.function.name == 'weather'
  assert tool.function.description == 'Get weather'
  assert tool.function.parameters.model_dump(exclude_none=True) == WEATHER_SCHEMA


def test_convert_tool_keeps_missing_description():
  from mcp import types

  tool = MCPClient._convert_tool(types.Tool(name='ping', inputSchema={'type': 'object'}))
  assert tool.function.name == 'ping'
  assert tool.function.description is None
  assert tool.function.parameters.type == 'object'


async def test_list_tools_returns_ollama_tools_in_order(fake_mcp):
  server = fake_mcp(tool_pages={None: tool_page(['weather', 'clock'])})
  async with MCPClient(server.url, TOKEN) as client:
    tools = await client.list_tools()
  assert [tool.function.name for tool in tools] == ['weather', 'clock']
  assert all(isinstance(tool, ollama.Tool) for tool in tools)
  assert tools[0].function.description == 'weather description'
  assert tools[0].function.parameters.model_dump(exclude_none=True) == WEATHER_SCHEMA
  assert server.methods.count('tools/list') == 1


async def test_list_tools_returns_empty_list(fake_mcp):
  server = fake_mcp(tool_pages={None: {'tools': []}})
  async with MCPClient(server.url, TOKEN) as client:
    assert await client.list_tools() == []


async def test_list_tools_follows_next_cursor(fake_mcp):
  pages = {
    None: tool_page(['weather'], next_cursor='page-2'),
    'page-2': tool_page(['clock'], next_cursor='page-3'),
    'page-3': tool_page(['search']),
  }
  server = fake_mcp(tool_pages=pages)
  async with MCPClient(server.url, TOKEN) as client:
    tools = await client.list_tools()
  assert [tool.function.name for tool in tools] == ['weather', 'clock', 'search']
  list_requests = [r['message'] for r in server.requests if r['method'] == 'tools/list']
  assert [r.get('params') for r in list_requests] == [None, {'cursor': 'page-2'}, {'cursor': 'page-3'}]


async def test_list_tools_stops_on_repeated_cursor(fake_mcp):
  pages = {
    None: tool_page(['weather'], next_cursor='page-2'),
    'page-2': tool_page(['clock'], next_cursor='page-2'),
  }
  server = fake_mcp(tool_pages=pages)
  async with MCPClient(server.url, TOKEN) as client:
    tools = await client.list_tools()
  assert [tool.function.name for tool in tools] == ['weather', 'clock']
  assert server.methods.count('tools/list') == 2


async def test_list_tools_sends_no_tools_call(fake_mcp):
  server = fake_mcp(tool_pages={None: tool_page(['weather'])})
  async with MCPClient(server.url, TOKEN) as client:
    await client.list_tools()
  assert not any(method.startswith('tools/call') for method in server.methods)


async def test_list_tools_works_with_chat_and_python_function(fake_mcp):
  server = fake_mcp(tool_pages={None: tool_page(['weather'])})
  calls = []
  captured = {}

  def local_function(city: str) -> str:
    """Return the local greeting for a city.

    Args:
      city (string): City name.
    """
    calls.append(city)
    return city

  def handle(request):
    assert request.method == 'POST'
    assert request.url.path == '/api/chat'
    body = json.loads(request.content)
    captured['body'] = body
    return httpx.Response(
      200,
      json={
        'model': 'test-model',
        'created_at': '2026-01-01T00:00:00Z',
        'message': {'role': 'assistant', 'content': 'done'},
        'done': True,
      },
    )

  async with MCPClient(server.url, TOKEN) as client:
    mcp_tools = await client.list_tools()
    async with ollama.AsyncClient(host='http://ollama.test', transport=httpx.MockTransport(handle)) as chat_client:
      response = await chat_client.chat(
        model='test-model',
        messages=[{'role': 'user', 'content': 'hi'}],
        tools=[local_function, *mcp_tools],
      )

  assert response.message.content == 'done'
  sent = captured['body']['tools']
  assert [tool['function']['name'] for tool in sent] == ['local_function', 'weather']
  assert sent[0]['function']['description'] == 'Return the local greeting for a city.'
  assert sent[1]['function']['description'] == 'weather description'
  assert sent[1]['function']['parameters'] == WEATHER_SCHEMA
  assert calls == []
  assert server.methods.count('tools/list') == 1
  assert not any(method.startswith('tools/call') for method in server.methods)


async def test_call_tool_round_trip(fake_mcp):
  image = base64.b64encode(b'\x89PNG\r\n\x1a\n').decode()
  blocks = [
    {'type': 'text', 'text': 'Forecast'},
    {'type': 'text', 'text': 'Zürich'},
    {'type': 'image', 'data': image, 'mimeType': 'image/png'},
  ]
  server = fake_mcp(tool_pages={None: tool_page(['weather'])}, call_result={'content': blocks, 'structuredContent': {'city': 'Zürich'}})
  async with MCPClient(server.url, TOKEN) as client:
    await client.list_tools()
    message = await client.call_tool('weather', MappingProxyType({'city': 'Zürich'}))
  assert isinstance(message, ollama.Message)
  calls = [r['message']['params'] for r in server.requests if r['method'] == 'tools/call']
  assert calls == [{'name': 'weather', 'arguments': {'city': 'Zürich'}}]

  def handle(request):
    assert json.loads(request.content)['messages'] == [{'role': 'tool', 'tool_name': 'weather', 'content': 'Forecast\nZürich\n{"city": "Zürich"}', 'images': [image]}]
    return httpx.Response(200, json={'message': {'role': 'assistant', 'content': 'done'}})

  async with ollama.AsyncClient(host='http://ollama.test', transport=httpx.MockTransport(handle)) as chat:
    await chat.chat(model='test', messages=[message])


@pytest.mark.parametrize(
  ('result', 'expected'),
  [
    ({'content': [], 'structuredContent': {}}, '{}'),
    ({'content': [{'type': 'text', 'text': 'Ready at B17'}], 'structuredContent': {'result': 'Ready at B17'}}, 'Ready at B17'),
    ({'content': [{'type': 'text', 'text': 'Ready'}], 'structuredContent': {'result': 'Ready', 'id': 123}}, 'Ready\n{"result": "Ready", "id": 123}'),
    ({'content': [{'type': 'text', 'text': '{"n":1}'}], 'structuredContent': {'n': 1}}, '{"n":1}'),
    ({'content': [{'type': 'text', 'text': 'Unknown city'}], 'isError': True}, 'Tool execution failed: Unknown city'),
    ({'content': [{'type': 'resource_link', 'uri': 'https://example.org/doc', 'name': 'doc'}]}, 'Resource: doc (https://example.org/doc)'),
    ({'content': [{'type': 'resource', 'resource': {'uri': 'file:///doc', 'text': 'notes'}}]}, 'notes'),
  ],
)
async def test_call_tool_content(fake_mcp, result, expected):
  server = fake_mcp(call_result=result, tool_pages={None: tool_page(['weather'])})
  async with MCPClient(server.url) as client:
    message = await client.call_tool('weather')
  assert message.content == expected
  assert message.images is None


@pytest.mark.parametrize(
  'block',
  [
    {'type': 'audio', 'data': 'YWJj', 'mimeType': 'audio/wav'},
    {'type': 'resource', 'resource': {'uri': 'file:///binary', 'blob': 'YWJj'}},
  ],
)
async def test_call_tool_warns_on_unsupported_content(fake_mcp, block):
  server = fake_mcp(call_result={'content': [block]}, tool_pages={None: tool_page(['weather'])})
  async with MCPClient(server.url) as client:
    with pytest.warns(UserWarning, match='not supported'):
      message = await client.call_tool('weather')
  assert message.content and 'Unsupported' in message.content and 'YWJj' not in message.content


async def test_call_tool_invalid_image(fake_mcp):
  server = fake_mcp(call_result={'content': [{'type': 'image', 'data': 'README.md', 'mimeType': 'image/png'}]}, tool_pages={None: tool_page(['weather'])})
  async with MCPClient(server.url) as client:
    with pytest.raises(ValueError, match='base64'):
      await client.call_tool('weather')


async def test_call_tool_protocol_failure_and_disconnected(fake_mcp):
  server = fake_mcp(call_error={'code': -32602, 'message': 'bad arguments'})
  client = MCPClient(server.url)
  async with client:
    with pytest.raises(mcp_errors.MCPError, match='bad arguments'):
      await client.call_tool('weather')
  with pytest.raises(RuntimeError, match='not connected'):
    await client.call_tool('weather')
