# SPDX-License-Identifier: AGPL-3.0-or-later
"""
persona_core — canonical persona primitives.

All services (reactions, surveys, social network, chat) import from here.

Public surface:
    from packages.persona_core import PersonaProfile, sample_personas
    from packages.persona_core.profiler import generate_facebook_profile
    from packages.persona_core.voice import build_system_prompt, build_comment_prompt
    from packages.persona_core.social import social_distance, reply_stance
"""
from .schema import PersonaProfile
from .sampler import sample_personas, apply_engagement_gate
from .social import social_distance, reply_stance

__all__ = [
    "PersonaProfile",
    "sample_personas",
    "apply_engagement_gate",
    "social_distance",
    "reply_stance",
]
