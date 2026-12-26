import tempfile
from base64 import b64encode
from pathlib import Path

import pytest

from ollama._types import ChatRequest, CreateRequest, GenerateRequest, Image, Message, ShowRequest


def test_image_serialization_bytes():
  image_bytes = b'test image bytes'
  encoded_string = b64encode(image_bytes).decode()
  img = Image(value=image_bytes)
  assert img.model_dump() == encoded_string


def test_image_serialization_base64_string():
  b64_str = 'dGVzdCBiYXNlNjQgc3RyaW5n'
  img = Image(value=b64_str)
  assert img.model_dump() == b64_str  # Should return as-is if valid base64


def test_image_serialization_long_base64_string():
  b64_str = 'dGVzdCBiYXNlNjQgc3RyaW5n' * 1000
  img = Image(value=b64_str)
  assert img.model_dump() == b64_str  # Should return as-is if valid base64


def test_image_serialization_plain_string():
  img = Image(value='not a path or base64')
  assert img.model_dump() == 'not a path or base64'  # Should return as-is


def test_image_serialization_path():
  with tempfile.NamedTemporaryFile() as temp_file:
    temp_file.write(b'test file content')
    temp_file.flush()
    img = Image(value=Path(temp_file.name))
    assert img.model_dump() == b64encode(b'test file content').decode()


def test_image_serialization_string_path():
  with tempfile.NamedTemporaryFile() as temp_file:
    temp_file.write(b'test file content')
    temp_file.flush()
    img = Image(value=temp_file.name)
    assert img.model_dump() == b64encode(b'test file content').decode()

  with pytest.raises(ValueError):
    img = Image(value='some_path/that/does/not/exist.png')
    img.model_dump()

  with pytest.raises(ValueError):
    img = Image(value='not an image')
    img.model_dump()


@pytest.mark.parametrize('extension', ['PNG', 'JPG', 'JPEG', 'WEBP'])
def test_image_serialization_string_path_uppercase_extension(extension):
  # A non-existent path with an uppercase image extension must be rejected the
  # same way its lowercase counterpart is, rather than being treated as base64.
  with pytest.raises(ValueError, match='does not exist'):
    Image(value=f'some_path/that/does/not/exist.{extension}').model_dump()

  # A bare filename with an uppercase extension can be valid base64, so without a
  # case-insensitive check it is silently accepted instead of raising.
  with pytest.raises(ValueError, match='does not exist'):
    Image(value=f'PHOTO.{extension}').model_dump()


@pytest.mark.parametrize('verbose', [None, False, True])
def test_show_request_serialization(verbose):
  expected = {'model': 'test-model'}
  if verbose is not None:
    expected['verbose'] = verbose
  assert ShowRequest(model='test-model', verbose=verbose).model_dump(exclude_none=True) == expected


def test_create_request_serialization():
  request = CreateRequest(model='test-model', from_='base-model', quantize='q4_0', files={'file1': 'content1'}, adapters={'adapter1': 'content1'}, template='test template', license='MIT', system='test system', parameters={'param1': 'value1'})

  serialized = request.model_dump()
  assert serialized['from'] == 'base-model'
  assert 'from_' not in serialized
  assert serialized['quantize'] == 'q4_0'
  assert serialized['files'] == {'file1': 'content1'}
  assert serialized['adapters'] == {'adapter1': 'content1'}
  assert serialized['template'] == 'test template'
  assert serialized['license'] == 'MIT'
  assert serialized['system'] == 'test system'
  assert serialized['parameters'] == {'param1': 'value1'}


def test_create_request_serialization_exclude_none_true():
  request = CreateRequest(model='test-model', from_=None, quantize=None)
  serialized = request.model_dump(exclude_none=True)
  assert serialized == {'model': 'test-model'}
  assert 'from' not in serialized
  assert 'from_' not in serialized
  assert 'quantize' not in serialized


def test_create_request_serialization_exclude_none_false():
  request = CreateRequest(model='test-model', from_=None, quantize=None)
  serialized = request.model_dump(exclude_none=False)
  assert 'from' in serialized
  assert 'quantize' in serialized
  assert 'adapters' in serialized
  assert 'from_' not in serialized


def test_create_request_serialization_license_list():
  request = CreateRequest(model='test-model', license=['MIT', 'Apache-2.0'])
  serialized = request.model_dump()
  assert serialized['license'] == ['MIT', 'Apache-2.0']


@pytest.mark.parametrize('level', ['low', 'medium', 'high', 'xhigh', 'max'])
def test_think_model_defined_levels_serialization(level):
  chat_req = ChatRequest(model='test-model', messages=[{'role': 'user', 'content': 'hi'}], think=level)
  assert chat_req.think == level
  assert chat_req.model_dump(exclude_none=True)['think'] == level

  gen_req = GenerateRequest(model='test-model', think=level)
  assert gen_req.think == level
  assert gen_req.model_dump(exclude_none=True)['think'] == level


def test_think_boolean_serialization():
  assert ChatRequest(model='test-model', think=True).model_dump(exclude_none=True)['think'] is True
  assert ChatRequest(model='test-model', think=False).model_dump(exclude_none=True)['think'] is False
  assert 'think' not in ChatRequest(model='test-model', think=None).model_dump(exclude_none=True)


def test_tool_call_function_index_serialization():
  indexed = Message(
    role='assistant',
    content='',
    tool_calls=[
      {'function': {'name': 'invoice_status', 'arguments': {'ref': 'INV-42'}, 'index': 0}},
      {'function': {'name': 'invoice_status', 'arguments': {'ref': 'INV-60'}, 'index': 1}},
    ],
  )
  assert indexed.tool_calls is not None
  assert [call.function.index for call in indexed.tool_calls] == [0, 1]
  assert [call['function']['index'] for call in indexed['tool_calls']] == [0, 1]
  dumped_indexed = indexed.model_dump(exclude_none=True)
  assert [call['function']['index'] for call in dumped_indexed['tool_calls']] == [0, 1]

  unindexed = Message(
    role='assistant',
    content='',
    tool_calls=[{'function': {'name': 'legacy', 'arguments': {}}}],
  )
  assert unindexed.tool_calls is not None
  assert unindexed.tool_calls[0].function.index is None
  assert 'index' not in unindexed.model_dump(exclude_none=True)['tool_calls'][0]['function']
