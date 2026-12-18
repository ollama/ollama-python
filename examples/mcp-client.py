"""Look up an order on a trusted MCP server and send the result back to Ollama."""

import asyncio
import os

from ollama import AsyncClient, Message
from ollama.mcp import MCPClient


async def main():
  model = os.getenv('OLLAMA_MODEL', 'qwen3:0.6b')
  url = os.getenv('MCP_URL', 'http://127.0.0.1:8000/mcp')
  messages = [Message(role='user', content='Use get_order_status for order 123. What is its current status?')]

  async with MCPClient(url, token=os.getenv('MCP_TOKEN')) as mcp, AsyncClient() as client:
    tools = [tool for tool in await mcp.list_tools() if tool.function and tool.function.name == 'get_order_status']
    if not tools:
      raise RuntimeError('The MCP server does not provide get_order_status')

    response = await client.chat(model=model, messages=messages, tools=tools, think=False, options={'temperature': 0})
    messages.append(response.message)
    if not response.message.tool_calls:
      raise RuntimeError('The model did not request a tool. Try a larger tool-capable model.')

    for call in response.message.tool_calls:
      function = call.function
      # Only allow the read-only lookup requested by the user.
      if function.name != 'get_order_status' or function.arguments != {'order_id': 123}:
        raise ValueError(f'Unexpected tool call: {function.name}')
      result = await mcp.call_tool(function.name, function.arguments)
      print('Tool result:', result.content)
      messages.append(result)

    response = await client.chat(model=model, messages=messages, think=False, options={'temperature': 0})
    print(response.message.content)


if __name__ == '__main__':
  asyncio.run(main())
