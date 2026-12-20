# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rolling answer summary for within-agent consistency."""


def build_answer_summary(answer_history: list[dict], max_recent: int = 5) -> str:
    """Build a concise summary of recent answers for injection into subsequent prompts."""
    recent = answer_history[-max_recent:]
    lines = [f"Q: {a['question_text']}\nA: {a['answer']}" for a in recent]
    return "\n\n".join(lines)
