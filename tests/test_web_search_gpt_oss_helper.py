from types import SimpleNamespace
from unittest.mock import Mock

from examples.web_search_gpt_oss_helper import Browser


def test_find_cursor_keeps_matches_from_its_source_page():
  client = Mock()
  client.web_fetch.side_effect = [SimpleNamespace(title='First', content='Price: $10'), SimpleNamespace(title='Second', content='Price: $20')]
  browser = Browser(client=client)
  browser.open(id='https://example.com/first')
  browser.find(pattern='Price')
  browser.open(id='https://example.com/second')
  browser.find(pattern='Price')

  assert 'Price: $10' in browser.open(cursor=1)['pageText']
  assert 'Price: $20' in browser.open(cursor=3)['pageText']


def test_repeated_search_keeps_link_ids_local_to_each_cursor():
  client = Mock()
  client.web_search.side_effect = [SimpleNamespace(results=[SimpleNamespace(title=name, url=f'https://example.com/{name}', content=name)]) for name in ('first', 'second')]
  browser = Browser(client=client)
  browser.search(query='news')
  browser.search(query='news')

  assert 'https://example.com/first' in browser.open(id=0, cursor=0)['pageText']
  assert 'https://example.com/second' in browser.open(id=0, cursor=1)['pageText']


def test_search_refreshes_url_cache_without_changing_an_open_page():
  client = Mock()
  url = 'https://example.com/prices'
  client.web_fetch.return_value = SimpleNamespace(title='Prices', content='Original price')
  client.web_search.return_value = SimpleNamespace(results=[SimpleNamespace(title='Prices', url=url, content='Updated price')])
  browser = Browser(client=client)
  browser.open(id=url)
  browser.search(query='prices')

  assert 'Original price' in browser.find(pattern='Original', cursor=0)['pageText']
  assert 'Updated price' in browser.open(id=url)['pageText']
  client.web_fetch.assert_called_once_with(url)
