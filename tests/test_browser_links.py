from unittest.mock import Mock

import pytest

from examples.web_search_gpt_oss_helper import Browser
from ollama import Client, WebFetchResponse, WebSearchResponse


@pytest.mark.parametrize('source', ['fetch', 'search'])
@pytest.mark.parametrize(
  ('link', 'expected'),
  [
    ('next', 'https://docs.example.org/guide/next'),
    ('/home', 'https://docs.example.org/home'),
    ('https://other.example.org/help', 'https://other.example.org/help'),
  ],
)
def test_open_markdown_link(source, link, expected):
  url = 'https://docs.example.org/guide/start'
  content = f'[More]({link})'
  client = Mock(spec=Client)
  client.web_fetch.return_value = WebFetchResponse(content=content)
  browser = Browser(client=client)
  if source == 'search':
    client.web_search.return_value = WebSearchResponse(results=[{'title': 'Guide', 'url': url, 'content': content}])
    browser.search(query='guide')
    browser.open(id=0)
  else:
    browser.open(id=url)

  browser.open(id=0)
  client.web_fetch.assert_called_with(expected)
