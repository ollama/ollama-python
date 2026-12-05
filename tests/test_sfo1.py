import SFO1


def test_construction_status_is_unavailable_without_a_live_source():
  response = SFO1.get_construction_update('T2_GATE_C34', 'gate')

  assert 'unavailable' in response.lower()
  assert '2024-10-27' not in response
  assert 'C35' not in response


def test_construction_queries_do_not_return_a_fixed_gate_status():
  response = SFO1.chat_with_aioc('construction update for gate C18')

  assert 'unavailable' in response.lower()
  assert 'T2_GATE_C34' not in response
  assert '2024-10-27' not in response


def test_routing_does_not_match_keywords_inside_other_words():
  assert SFO1.route_query('The gatekeeper is on duty') == 'GENERAL'
  assert SFO1.route_query('smokeless cooking area') == 'GENERAL'


def test_safety_responses_avoid_unverified_local_instructions():
  response = SFO1.chat_with_aioc('Fire near the terminal')

  assert 'local emergency services' in response
  assert 'airport staff' in response
  assert 'posted safety instructions' in response
  assert '911' not in response
  assert 'Assembly Point Gamma' not in response


def test_failure_handling_prioritizes_safety_queries():
  response = SFO1.handle_failure('Medical emergency', 1)

  assert 'local emergency services' in response
  assert 'LOCAL NUMBER' not in response


def test_failure_fallback_does_not_use_placeholder_contacts():
  response = SFO1.handle_failure('question about billing', 2)

  assert 'airport staff' in response
  assert 'XXXX' not in response
