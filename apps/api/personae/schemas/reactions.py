# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""Pydantic schemas for the Post Reactions API."""
from typing import Literal, Optional
from uuid import UUID
from datetime import datetime

from pydantic import BaseModel, Field, model_validator

Platform = Literal["facebook", "twitter", "instagram", "news_article"]
ReactionEmoji = Literal["like", "love", "haha", "wow", "sad", "angry", "none"]
PrivateSentiment = Literal["positive", "neutral", "negative"]


class ReactionLLMConfig(BaseModel):
    model: str = "claude-haiku-4-5-20251001"
    temperature: float = 0.8
    max_tokens: int = 500
    seed: Optional[int] = None


class PostReactionJobCreate(BaseModel):
    cohort_id: UUID
    post_text: str = Field(..., min_length=1, max_length=10_000)
    post_image_url: Optional[str] = None
    post_image_base64: Optional[str] = None
    platform: Platform = "facebook"
    llm_config: ReactionLLMConfig = Field(default_factory=ReactionLLMConfig)

    @model_validator(mode="after")
    def not_both_image_inputs(self) -> "PostReactionJobCreate":
        if self.post_image_url and self.post_image_base64:
            raise ValueError("Provide post_image_url OR post_image_base64, not both.")
        return self


class PostReactionJobRead(BaseModel):
    id: UUID
    cohort_id: UUID
    platform: str
    post_text: str
    status: str
    progress: dict
    image_description: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    cost_estimate_usd: Optional[float] = None

    model_config = {"from_attributes": True}


class PostReactionResultRead(BaseModel):
    id: UUID
    job_id: UUID
    persona_id: UUID
    reaction_emoji: ReactionEmoji
    would_comment: bool
    comment_text: Optional[str]
    would_share: bool
    private_sentiment: PrivateSentiment
    engagement_reason: str
    parse_status: str
    token_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class PostReactionResultsPage(BaseModel):
    job_id: UUID
    status: str
    total: int
    results: list[PostReactionResultRead]
