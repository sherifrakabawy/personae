# SPDX-License-Identifier: AGPL-3.0-or-later
"""InputModeRouter: applies input mode logic to prompt assembly."""
from typing import Optional


class InputModeRouter:
    """
    Routes PCR/WSS inputs according to the run's input_mode:
      guided      — built-in PCR + WSS enabled
      augmented   — built-in + researcher-supplied supplements
      override    — researcher replaces specific built-in components
      custom_only — researcher inputs only; built-in grounding disabled
    """

    def __init__(self, input_mode: str = "guided"):
        self.input_mode = input_mode

    def get_pcr_entries(
        self, builtin: list, custom: Optional[list] = None
    ) -> list:
        if self.input_mode == "custom_only":
            return custom or []
        if self.input_mode == "augmented":
            return builtin + (custom or [])
        if self.input_mode == "override":
            return custom if custom else builtin
        return builtin  # guided

    def get_wss_snapshot(
        self, builtin: Optional[dict], custom: Optional[dict] = None
    ) -> Optional[dict]:
        if self.input_mode == "custom_only":
            return custom
        if self.input_mode in ("augmented", "override"):
            return custom or builtin
        return builtin  # guided
