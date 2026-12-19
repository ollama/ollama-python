import builtins

import pytest

import SFO1


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("There is smoke near the terminal", "SAFETY"),
        ("I need medical help", "SAFETY"),
        ("What construction is happening?", "CONSTRUCTION"),
        ("Is Gate 42 closed?", "CONSTRUCTION"),
        ("What is my flight status?", "OPERATIONS"),
        ("Are arrivals delayed?", "OPERATIONS"),
        ("Tell me about the weather", "GENERAL"),
    ],
)
def test_route_query(query, expected):
    assert SFO1.route_query(query) == expected


def test_safety_response_is_immediate_escalation():
    response = SFO1.respond("There is a fire")

    assert "call 911" in response.lower()
    assert "emergency responders" in response.lower()


@pytest.mark.parametrize(
    ("query", "expected_text"),
    [
        ("What construction is happening?", "construction and gate status"),
        ("What is my flight status?", "airport operations desk"),
        ("Tell me about the weather", "please rephrase your question"),
    ],
)
def test_response_by_category(query, expected_text):
    assert expected_text in SFO1.respond(query).lower()


def test_exit_commands_return_empty_response():
    assert SFO1.respond("quit") == ""
    assert SFO1.respond("exit") == ""


def test_main_quit(capsys, monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda _prompt: "quit")

    assert SFO1.main() == 0
    assert "Goodbye." in capsys.readouterr().out
