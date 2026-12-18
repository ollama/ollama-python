"""Connect to an existing MCP server over Streamable HTTP.

Requires the optional ``mcp`` extra::

  pip install 'ollama[mcp]'

This module establishes an MCP session, offers an optional Bearer token check,
converts MCP tool listings to Ollama tool definitions, and converts MCP tool call
results to Ollama tool messages. It does not run an agent loop or touch models.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import re
import warnings
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit

from ollama._types import Image, Message, Tool

__all__ = [
  'MCPAuthError',
  'MCPClient',
]

_AUTH_STATUSES = (401, 403)
# RFC 6750 b64token: printable ASCII without separators
_TOKEN_RE = re.compile(r'^[A-Za-z0-9\-._~+/]+=*$')


def _is_loopback(host: str) -> bool:
  if host == 'localhost':
    return True
  try:
    return ipaddress.ip_address(host).is_loopback
  except ValueError:
    return False


class MCPAuthError(Exception):
  """The MCP server rejected the Bearer token with HTTP 401 or 403."""

  def __init__(self, message: str, *, status: int | None = None):
    super().__init__(message)
    self.status = status


def _validate_url(url: str) -> str:
  if not isinstance(url, str) or not url or any(ch.isspace() for ch in url):
    raise ValueError('MCP server url must be a non-empty string without whitespace')
  parts = urlsplit(url)
  if parts.username is not None or parts.password is not None:
    raise ValueError('MCP server url must not contain credentials')
  host = (parts.hostname or '').lower()
  if parts.scheme not in ('https', 'http') or not host:
    raise ValueError('MCP server url must use https (or http for loopback) and include a host')
  if parts.scheme == 'http' and not _is_loopback(host):
    raise ValueError('MCP server url must use https unless it targets a loopback address')
  try:
    _ = parts.port
  except ValueError as exc:
    raise ValueError('MCP server url has an invalid port') from exc
  return url


def _validate_token(token: Any) -> str:
  if not isinstance(token, str):
    raise ValueError('Bearer token must be a string')
  if not token or not _TOKEN_RE.fullmatch(token):
    raise ValueError('Bearer token is empty or contains invalid characters')
  return token


def _auth_headers(token: str | None) -> dict[str, str]:
  if token is None:
    return {}
  return {'Authorization': f'Bearer {_validate_token(token)}'}


class _AuthStatus:
  """Holds the first 401/403 response status seen by the HTTP response hook."""

  __slots__ = ('status',)

  def __init__(self):
    self.status: int | None = None


def _unwrap_single(exc: BaseException) -> BaseException:
  """Unwrap nested ExceptionGroups that have exactly one cause.

  Works for the builtin ExceptionGroup (3.11+) and the exceptiongroup backport (3.10).
  Groups with several causes are returned untouched.
  """
  while True:
    inner = getattr(exc, 'exceptions', None)
    if inner is None or len(inner) != 1:
      return exc
    exc = inner[0]


def _auth_error(status: int) -> MCPAuthError:
  reason = 'Unauthorized' if status == 401 else 'Forbidden'
  return MCPAuthError(f'MCP server rejected the Bearer token (HTTP {status} {reason})', status=status)


@asynccontextmanager
async def _session(url: str, token: str | None, auth: _AuthStatus):
  """Open one initialized MCP session; yields (session, initialize_result)."""
  try:
    import httpx2
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client
  except ImportError as exc:
    raise ImportError("MCP support requires the optional 'mcp' extra: pip install 'ollama[mcp]'") from exc

  url = _validate_url(url)
  headers = _auth_headers(token)

  async def record(response: Any) -> None:
    if auth.status is None and response.status_code in _AUTH_STATUSES:
      auth.status = response.status_code

  async with (
    httpx2.AsyncClient(
      headers=headers,
      follow_redirects=False,
      trust_env=False,
      timeout=httpx2.Timeout(15.0, read=60.0),
      event_hooks={'response': [record]},
    ) as http_client,
    streamable_http_client(url, http_client=http_client) as (read_stream, write_stream),
    ClientSession(read_stream, write_stream) as session,
  ):
    result = await session.initialize()
    yield session, result


class MCPClient:
  """Async context manager holding one initialized MCP session.

  Example::

    async with MCPClient('https://mcp.example.com/mcp', token) as client:
      print(client.initialize_result.server_info)

  The server URL must use HTTPS, or plain HTTP only for loopback addresses
  (``localhost``, ``127.0.0.1``, ``[::1]``). Redirects to another origin are never followed.
  A rejected Bearer token (HTTP 401/403) raises :class:`MCPAuthError`; every other failure
  is raised as the native exception from the MCP SDK or the HTTP client (for example
  ``mcp.shared.exceptions.MCPError`` or ``httpx2.ConnectError``), with single-cause
  ``ExceptionGroup`` wrappers unwrapped at entry. An exception raised inside the
  ``async with`` block is re-raised by the SDK transport wrapped in an ``ExceptionGroup``.

  Call :meth:`check_token` before entering the context to verify the token in a separate
  short-lived session; the check is optional and the client can still be used afterwards.
  """

  def __init__(self, url: str, token: str | None = None):
    self.url = _validate_url(url)
    self._token = None if token is None else _validate_token(token)
    self._cm: Any = None
    self.session: Any = None
    self.initialize_result: Any = None

  async def _enter(self):
    if self._cm is not None:
      raise RuntimeError('MCPClient is already connected')
    auth = _AuthStatus()
    cm = _session(self.url, self._token, auth)
    try:
      session, result = await cm.__aenter__()
    except Exception as exc:
      if auth.status in _AUTH_STATUSES:
        raise _auth_error(auth.status) from None
      error = _unwrap_single(exc)
      if error is exc:
        raise
      raise error from None
    return cm, session, result

  async def __aenter__(self) -> MCPClient:
    cm, session, result = await self._enter()
    self._cm, self.session, self.initialize_result = cm, session, result
    return self

  async def __aexit__(self, exc_type, exc, tb) -> None:
    cm, self._cm = self._cm, None
    self.session = None
    self.initialize_result = None
    if cm is not None:
      await cm.__aexit__(exc_type, exc, tb)

  async def check_token(self) -> None:
    """Check that the client's token is accepted by the MCP server.

    Opens a separate short-lived session with the same URL and token, performs a single
    MCP ``initialize`` handshake and closes it. No tools are requested. Raises
    ``ValueError`` before any network I/O when the client was created without a token
    (or with a malformed one, already rejected by the constructor). Returns ``None`` when
    the server accepted the token; raises :class:`MCPAuthError` for HTTP 401/403 and
    native MCP SDK / HTTP client exceptions for anything else. The client remains usable
    with ``async with`` afterwards.

    Success only means the endpoint is reachable and accepted the token for initialization;
    it does not prove the token grants access to any particular tool or data.
    """
    if self._token is None:
      raise ValueError('Bearer token is required')
    cm, _session_obj, _result = await self._enter()
    try:
      await cm.__aexit__(None, None, None)
    except Exception as exc:
      error = _unwrap_single(exc)
      if error is exc:
        raise
      raise error from None

  @staticmethod
  def _convert_tool(tool: Any) -> Tool:
    """Convert an MCP ``types.Tool`` into an Ollama :class:`Tool`."""
    return Tool(
      type='function',
      function=Tool.Function(
        name=tool.name,
        description=tool.description,
        parameters=tool.input_schema,
      ),
    )

  async def list_tools(self) -> list[Tool]:
    """List the MCP server's tools as Ollama tool definitions.

    Requires an active ``async with`` session. Follows ``nextCursor`` pagination
    until the server stops returning a cursor or repeats one already seen.
    """
    if self.session is None:
      raise RuntimeError('MCPClient is not connected; use it inside an async with block')
    try:
      from mcp import types
    except ImportError as exc:
      raise ImportError("MCP support requires the optional 'mcp' extra: pip install 'ollama[mcp]'") from exc

    tools: list[Tool] = []
    cursor: str | None = None
    seen: set[str] = set()
    while True:
      params = None if cursor is None else types.PaginatedRequestParams(cursor=cursor)
      result = await self.session.list_tools(params=params)
      tools.extend(self._convert_tool(tool) for tool in result.tools)
      next_cursor = result.next_cursor
      if not next_cursor or next_cursor in seen:
        break
      seen.add(next_cursor)
      cursor = next_cursor
    return tools

  async def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> Message:
    """Call one MCP tool and convert its result into an Ollama tool message.

    Requires an active ``async with`` session. ``arguments`` may be any mapping
    (for example ``tool_call.function.arguments``) and is sent as a plain dict.
    MCP transport and protocol errors are raised unchanged; a tool result with
    ``isError`` is returned as a message whose content starts with
    ``Tool execution failed:``. This method performs exactly one call.
    """
    if self.session is None:
      raise RuntimeError('MCPClient is not connected; use it inside an async with block')
    result = await self.session.call_tool(name, dict(arguments or {}))
    return self._convert_result(name, result)

  @staticmethod
  def _convert_result(name: str, result: Any) -> Message:
    """Convert an MCP ``types.CallToolResult`` into an Ollama :class:`Message`."""
    from mcp import types

    parts: list[str] = []
    images: list[Image] = []
    for block in result.content:
      if isinstance(block, types.TextContent):
        parts.append(block.text)
      elif isinstance(block, types.ImageContent):
        try:
          images.append(Image(value=base64.b64decode(block.data, validate=True)))
        except ValueError as exc:
          raise ValueError(f'Invalid base64 image data ({block.mime_type})') from exc
      elif isinstance(block, types.ResourceLink):
        parts.append(f'Resource: {block.name} ({block.uri})')
      elif isinstance(block, types.EmbeddedResource):
        resource = block.resource
        if isinstance(resource, types.TextResourceContents):
          parts.append(resource.text)
        else:
          warnings.warn('Binary resource content is not supported', stacklevel=3)
          parts.append('Unsupported binary resource')
      elif isinstance(block, types.AudioContent):
        warnings.warn(f'Audio content is not supported: {block.mime_type}', stacklevel=3)
        parts.append(f'Unsupported audio content: {block.mime_type}')
      else:
        warnings.warn(f'Unsupported MCP content type: {block.type}', stacklevel=3)
        parts.append(f'Unsupported content: {block.type}')

    structured = result.structured_content
    # The MCP SDK also wraps plain text results in a single `result` field.
    if structured is not None and not any(structured == {'result': part} or _same_json(part, structured) for part in parts):
      parts.append(json.dumps(structured, ensure_ascii=False))

    content = '\n'.join(parts)
    if result.is_error:
      content = f'Tool execution failed: {content}' if content else 'Tool execution failed:'
    return Message(role='tool', tool_name=name, content=content, images=images or None)


def _same_json(text: str, structured: Any) -> bool:
  """Return True when ``text`` is a JSON document equal to ``structured``."""
  try:
    return json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False) == json.dumps(structured, sort_keys=True, ensure_ascii=False)
  except (TypeError, ValueError):
    return False
