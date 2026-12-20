# SPDX-License-Identifier: AGPL-3.0-or-later
from typing import Optional
from uuid import UUID
from pydantic import BaseModel


class QuestionCreate(BaseModel):
    page_id: Optional[str] = None
    type: str
    text: str
    options: Optional[list] = None
    scale: Optional[dict] = None
    required: bool = True
    persona_hint: Optional[str] = None
    order: int = 0


class QuestionRead(QuestionCreate):
    id: UUID
    survey_id: UUID


class SurveySubject(BaseModel):
    """
    Optional: the specific product, service, policy, or brand this survey is about.
    When set, real-time topic sentiment is fetched from news/social media at run time
    and injected into every agent's system prompt.
    """
    name: str
    type: str = "other"   # see TOPIC_TYPES in topic_sentiment.py
    aliases: Optional[list[str]] = None   # alternative names for search
    scope: Optional[list[str]] = None     # ISO country codes where it operates


class SurveyCreate(BaseModel):
    title: str
    description: Optional[str] = None
    pages: Optional[list] = None
    logic: Optional[list] = None
    settings: Optional[dict] = None
    questions: Optional[list[QuestionCreate]] = None
    subject: Optional[SurveySubject] = None


class SurveyRead(BaseModel):
    id: UUID
    title: str
    description: Optional[str] = None
    status: str
