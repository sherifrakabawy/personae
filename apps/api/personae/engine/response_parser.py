# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""ResponseParser: extracts structured values from raw LLM output for each question type."""
import re
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ParseResult:
    parsed_value: Optional[Any]
    parse_status: str  # ok | fallback | failed
    raw: str


class ResponseParser:
    def parse(self, raw: str, question_type: str, question: Any) -> ParseResult:
        raw = raw.strip()
        method = getattr(self, f"_parse_{question_type}", self._parse_fallback)
        return method(raw, question)

    def _parse_multiple_choice(self, raw: str, question: Any) -> ParseResult:
        options: list = getattr(question, "options", None) or []
        for opt in options:
            if str(opt).lower() == raw.lower():
                return ParseResult(opt, "ok", raw)
        for opt in options:
            if str(opt).lower() in raw.lower():
                return ParseResult(opt, "fallback", raw)
        return ParseResult(raw, "fallback", raw)

    def _parse_checkbox(self, raw: str, question: Any) -> ParseResult:
        options: list = getattr(question, "options", None) or []
        selected: list = []
        parts = [p.strip() for p in raw.replace(";", ",").split(",")]
        for part in parts:
            for opt in options:
                if str(opt).lower() == part.lower() or str(opt).lower() in part.lower():
                    if opt not in selected:
                        selected.append(opt)
        return ParseResult(selected or [raw], "ok" if selected else "fallback", raw)

    def _parse_likert(self, raw: str, question: Any) -> ParseResult:
        return self._parse_numeric(raw)

    def _parse_rating(self, raw: str, question: Any) -> ParseResult:
        return self._parse_numeric(raw)

    def _parse_nps(self, raw: str, question: Any) -> ParseResult:
        result = self._parse_numeric(raw)
        if result.parsed_value is not None:
            val = max(0, min(10, int(result.parsed_value)))
            return ParseResult(val, result.parse_status, raw)
        return result

    def _parse_ranking(self, raw: str, question: Any) -> ParseResult:
        parts = [p.strip() for p in re.split(r"\s*>\s*", raw)]
        return ParseResult(parts if parts else [raw], "ok" if parts else "fallback", raw)

    def _parse_open_text(self, raw: str, question: Any) -> ParseResult:
        return ParseResult(raw, "ok", raw)

    def _parse_matrix(self, raw: str, question: Any) -> ParseResult:
        result: dict = {}
        for line in raw.strip().split("\n"):
            if ":" in line:
                k, _, v = line.partition(":")
                result[k.strip()] = v.strip()
        return ParseResult(result if result else raw, "ok" if result else "fallback", raw)

    def _parse_demographic(self, raw: str, question: Any) -> ParseResult:
        return self._parse_multiple_choice(raw, question)

    def _parse_numeric(self, raw: str) -> ParseResult:
        match = re.search(r"-?\d+(?:\.\d+)?", raw)
        if match:
            return ParseResult(float(match.group()), "ok", raw)
        return ParseResult(None, "failed", raw)

    def _parse_fallback(self, raw: str, question: Any) -> ParseResult:
        return ParseResult(raw, "fallback", raw)
