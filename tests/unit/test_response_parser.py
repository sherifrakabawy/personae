# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for ResponseParser."""
import pytest
from personae.engine.response_parser import ResponseParser, ParseResult


class MockQuestion:
    def __init__(self, options=None, qtype="multiple_choice"):
        self.options = options or []
        self.type = qtype


parser = ResponseParser()


def test_multiple_choice_exact_match():
    q = MockQuestion(options=["Agree", "Disagree", "Neutral"])
    result = parser.parse("Agree", "multiple_choice", q)
    assert result.parsed_value == "Agree"
    assert result.parse_status == "ok"


def test_multiple_choice_case_insensitive():
    q = MockQuestion(options=["Agree", "Disagree"])
    result = parser.parse("agree", "multiple_choice", q)
    assert result.parsed_value == "Agree"
    assert result.parse_status == "ok"


def test_multiple_choice_substring_fallback():
    q = MockQuestion(options=["Strongly Agree", "Agree"])
    result = parser.parse("I would say Agree with this", "multiple_choice", q)
    assert result.parse_status == "fallback"


def test_checkbox_returns_list():
    q = MockQuestion(options=["Option A", "Option B", "Option C"])
    result = parser.parse("Option A, Option C", "checkbox", q)
    assert isinstance(result.parsed_value, list)
    assert "Option A" in result.parsed_value
    assert "Option C" in result.parsed_value


def test_nps_clamped():
    q = MockQuestion()
    result = parser.parse("15", "nps", q)
    assert result.parsed_value == 10

    result = parser.parse("-3", "nps", q)
    assert result.parsed_value == 0


def test_likert_numeric_extraction():
    q = MockQuestion()
    result = parser.parse("I would rate this a 4 out of 5", "likert", q)
    assert result.parsed_value == 4.0
    assert result.parse_status == "ok"


def test_likert_no_number_fails():
    q = MockQuestion()
    result = parser.parse("I strongly disagree", "likert", q)
    assert result.parse_status == "failed"
    assert result.parsed_value is None


def test_open_text_passthrough():
    q = MockQuestion()
    result = parser.parse("This is my free-text answer.", "open_text", q)
    assert result.parsed_value == "This is my free-text answer."
    assert result.parse_status == "ok"


def test_ranking_parsed():
    q = MockQuestion(options=["A", "B", "C"])
    result = parser.parse("A > C > B", "ranking", q)
    assert result.parsed_value == ["A", "C", "B"]


def test_matrix_parsed():
    q = MockQuestion()
    result = parser.parse("Row1: 4\nRow2: 2", "matrix", q)
    assert isinstance(result.parsed_value, dict)
    assert result.parsed_value["Row1"] == "4"


def test_unknown_type_fallback():
    q = MockQuestion()
    result = parser.parse("some answer", "unknown_type", q)
    assert result.parse_status == "fallback"
