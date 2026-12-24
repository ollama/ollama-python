from pathlib import Path
from unittest.mock import Mock

import pytest

from ollama import Client, WebFetchResponse, WebSearchResponse


@pytest.fixture
def browser_client(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'examples'))
  from web_search_gpt_oss_helper import Browser

  client = Mock(spec=Client)
  return Browser(client=client), client


@pytest.mark.parametrize('content', [None, '', '  \n '])
def test_open_fetches_a_search_result_without_content_only_once(browser_client, content):
  url = 'https://example.org/article'
  browser, client = browser_client
  client.web_search.return_value = WebSearchResponse(results=[{'title': 'Article', 'url': url, 'content': content}])
  client.web_fetch.return_value = WebFetchResponse(title='Article', content='Full article text')

  browser.search(query='article')
  client.web_fetch.assert_not_called()
  assert 'Full article text' in browser.open(id=0)['pageText']

  # Another result with no text must not replace the already fetched page.
  browser.search(query='article again')
  assert 'Full article text' in browser.open(id=url)['pageText']
  client.web_fetch.assert_called_once_with(url)


def test_open_reuses_search_content_when_present(browser_client):
  browser, client = browser_client
  client.web_search.return_value = WebSearchResponse(results=[{'title': 'Article', 'url': 'https://example.org/article', 'content': 'Search body'}])

  browser.search(query='article')
  assert 'Search body' in browser.open(id=0)['pageText']
  client.web_fetch.assert_not_called()
