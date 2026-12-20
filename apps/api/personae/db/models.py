# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""SQLModel database models for Personae."""
import uuid
from datetime import datetime
from typing import Optional
from sqlmodel import SQLModel, Field, Column
from sqlalchemy import JSON


def _uuid() -> uuid.UUID:
    return uuid.uuid4()


class Survey(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    title: str
    description: Optional[str] = None
    pages: Optional[list] = Field(default=None, sa_column=Column(JSON))
    logic: Optional[list] = Field(default=None, sa_column=Column(JSON))
    # Optional survey subject — drives real-time topic sentiment fetching at run time
    subject: Optional[dict] = Field(
        default=None, sa_column=Column(JSON),
        description=(
            "SurveySubject: {name, type, aliases[], scope[]} — "
            "if set, real-time topic sentiment is fetched when a run is created"
        )
    )
    settings: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    status: str = "draft"  # draft | published | archived
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class Question(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    survey_id: uuid.UUID = Field(foreign_key="survey.id", index=True)
    page_id: Optional[str] = None
    type: str  # multiple_choice|checkbox|likert|rating|nps|ranking|open_text|matrix|demographic
    text: str
    options: Optional[list] = Field(default=None, sa_column=Column(JSON))
    scale: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    required: bool = True
    persona_hint: Optional[str] = None
    order: int = 0


class Cohort(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    name: str
    size: int
    sampling_strategy: str = "census_weighted"  # census_weighted|uniform|custom_distribution
    demographic_dimensions: Optional[list] = Field(default=None, sa_column=Column(JSON))
    persona_enrichments: Optional[list] = Field(default=None, sa_column=Column(JSON))
    country_context: Optional[str] = None  # ISO code
    custom_pcr: Optional[str] = None
    custom_wss: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Persona(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    cohort_id: uuid.UUID = Field(foreign_key="cohort.id", index=True)
    attributes: dict = Field(default_factory=dict, sa_column=Column(JSON))
    enrichment_text: Optional[str] = None
    system_prompt: Optional[str] = None
    seed: int = 0


class WorldStateSnapshot(SQLModel, table=True):
    __tablename__ = "worldstatesnapshot"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    country_data: dict = Field(default_factory=dict, sa_column=Column(JSON))


class PCRModule(SQLModel, table=True):
    __tablename__ = "pcrmodule"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    name: str
    version: str
    source: str = "built_in"  # built_in | researcher_provided
    entries: list = Field(default_factory=list, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SimulationRun(SQLModel, table=True):
    __tablename__ = "simulationrun"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    survey_id: uuid.UUID = Field(foreign_key="survey.id", index=True)
    cohort_id: uuid.UUID = Field(foreign_key="cohort.id")
    llm_config: dict = Field(default_factory=dict, sa_column=Column(JSON))
    input_mode: str = "guided"  # guided|augmented|override|custom_only
    status: str = "queued"  # queued|running|complete|failed
    progress: dict = Field(
        default_factory=lambda: {"completed": 0, "total": 0, "errors": 0},
        sa_column=Column(JSON),
    )
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    cost_estimate_usd: Optional[float] = None
    world_state_snapshot_id: Optional[uuid.UUID] = Field(
        default=None, foreign_key="worldstatesnapshot.id"
    )
    topic_sentiment_snapshot_id: Optional[uuid.UUID] = Field(
        default=None, foreign_key="topicsentimentsnapshot.id"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)


class TopicSentimentSnapshot(SQLModel, table=True):
    """
    Real-time topic-specific sentiment snapshot, fetched at run creation time.
    Attached to a SimulationRun when the survey has a subject defined.
    Stored for reproducibility — the snapshot captures what the world said
    about the survey subject at the moment the run was started.
    """
    __tablename__ = "topicsentimentsnapshot"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    subject_name: str
    subject_type: str
    subject_scope: list = Field(default_factory=list, sa_column=Column(JSON))
    # {country_iso: {segment_key: topic_sentiment_dict}}
    country_segments: dict = Field(default_factory=dict, sa_column=Column(JSON))
    # Raw signal counts for provenance: {country: {gdelt_articles: N, reddit_posts: N}}
    raw_signal_counts: dict = Field(default_factory=dict, sa_column=Column(JSON))
    fetched_at: datetime = Field(default_factory=datetime.utcnow)


class Response(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    run_id: uuid.UUID = Field(foreign_key="simulationrun.id", index=True)
    persona_id: uuid.UUID = Field(foreign_key="persona.id", index=True)
    question_id: uuid.UUID = Field(foreign_key="question.id")
    raw_llm_output: str
    parsed_value: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    token_count: int = 0
    parse_status: str = "ok"  # ok | fallback | failed
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SegmentLifeProfile(SQLModel, table=True):
    """
    Simulated life profile for a typical member of a demographic segment.
    Generated once per country/segment pair via the life_sim pipeline.
    Stored for reuse across all persona instances in that segment.
    """
    __tablename__ = "segmentlifeprofile"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    country_iso: str = Field(index=True)
    segment_key: str = Field(index=True)        # e.g. "urban_18_34"
    segment_description: str
    persona_archetype: str
    narrative_summary: str
    # Full profile as JSON (matches SegmentLifeProfile pydantic schema)
    profile_data: dict = Field(default_factory=dict, sa_column=Column(JSON))
    # Pre-extracted survey-relevant facts for fast prompt injection
    survey_relevant_facts: list = Field(default_factory=list, sa_column=Column(JSON))
    llm_model_used: str
    schema_version: str = "1.0"
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class PostReactionJob(SQLModel, table=True):
    __tablename__ = "postreactionjob"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)

    # Input
    cohort_id: uuid.UUID = Field(foreign_key="cohort.id", index=True)
    post_text: str
    post_image_url: Optional[str] = None
    post_image_base64: Optional[str] = None   # cleared after vision preprocessing; not persisted long-term
    platform: str = "facebook"                 # facebook | twitter | instagram | news_article
    image_description: Optional[str] = None    # LLM-generated vision description, stored for reproducibility

    # LLM config
    llm_config: dict = Field(default_factory=dict, sa_column=Column(JSON))

    # Job state
    status: str = "queued"                     # queued | running | complete | failed
    progress: dict = Field(
        default_factory=lambda: {"completed": 0, "total": 0, "errors": 0},
        sa_column=Column(JSON),
    )

    # Grounding snapshot FK (same WSS reuse pattern as SimulationRun)
    world_state_snapshot_id: Optional[uuid.UUID] = Field(
        default=None, foreign_key="worldstatesnapshot.id"
    )

    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    cost_estimate_usd: Optional[float] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class PostReactionResult(SQLModel, table=True):
    __tablename__ = "postreactionresult"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    job_id: uuid.UUID = Field(foreign_key="postreactionjob.id", index=True)
    persona_id: uuid.UUID = Field(foreign_key="persona.id", index=True)

    # Parsed outputs
    reaction_emoji: str                         # like | love | haha | wow | sad | angry | none
    would_comment: bool
    comment_text: Optional[str] = None
    would_share: bool
    private_sentiment: str                      # positive | neutral | negative
    engagement_reason: str

    # Provenance
    raw_llm_output: str
    token_count: int = 0
    parse_status: str = "ok"                    # ok | fallback | failed
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SocialPersona(SQLModel, table=True):
    """
    A persistent synthetic persona for the social network.

    Distinct from the survey Persona (which is ephemeral and cohort-scoped).
    Stores core demographics + the full generated FacebookProfile as JSON
    so the identity is stable across sessions.
    """
    __tablename__ = "socialpersona"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)

    # Core demographics (mirrors PersonaProfile)
    seed: int = Field(index=True)
    age: str                          # "18-34" | "35-54" | "55+"
    gender: str                       # "male" | "female"
    residence: str                    # "urban" | "rural"
    education: str                    # "none" | "primary" | "secondary" | "tertiary"
    wealth_tier: str                  # "low" | "lower_middle" | "upper_middle" | "high"
    country: str = "eg"
    city: Optional[str] = None
    marital_status: Optional[str] = None
    occupation: Optional[str] = None

    # Full FacebookProfile stored as JSON (None until profile is generated)
    facebook_profile: Optional[dict] = Field(default=None, sa_column=Column(JSON))

    # Deep persona file reference (M2) — set when this persona has a rich file
    deep_persona_id:   Optional[str] = Field(default=None)   # DeepPersona.persona_id
    deep_persona_name: Optional[str] = Field(default=None)   # display name from deep file

    created_at: datetime = Field(default_factory=datetime.utcnow)


class FeedPost(SQLModel, table=True):
    """
    A post in the social network feed.

    May be authored by a SocialPersona (autonomous) or a real user (author_persona_id=None).
    """
    __tablename__ = "feedpost"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)

    # None → posted by the real user
    author_persona_id: Optional[uuid.UUID] = Field(
        default=None, foreign_key="socialpersona.id", index=True
    )
    # Display label when author_persona_id is None (e.g. "You")
    author_label: Optional[str] = None

    text: str
    platform: str = "facebook"
    topic_tag: Optional[str] = None            # e.g. "economy", "politics", "personal"
    image_url: Optional[str] = None            # original image URL provided by poster
    image_description: Optional[str] = None    # LLM-generated vision description (auto from image_url)

    # Poll fields (None = regular post, not-None = poll)
    poll_options: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    poll_market_context: Optional[str] = Field(default=None)

    # Reaction generation status
    reactions_status: str = "pending"          # pending | running | complete
    created_at: datetime = Field(default_factory=datetime.utcnow)


class FeedReaction(SQLModel, table=True):
    """
    A single persona's reaction to a FeedPost, or a reply to another reaction.
    Generated by the reactions engine; one row per (post, persona).
    """
    __tablename__ = "feedreaction"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    post_id: uuid.UUID = Field(foreign_key="feedpost.id", index=True)
    persona_id: uuid.UUID = Field(foreign_key="socialpersona.id", index=True)

    # If set, this row is a reply to another comment (one level deep)
    parent_reaction_id: Optional[uuid.UUID] = Field(
        default=None, foreign_key="feedreaction.id", index=True
    )

    emoji: str                                 # like|love|haha|wow|sad|angry|none
    comment_text: Optional[str] = None
    meme_url: Optional[str] = None             # imgflip meme URL attached to comment
    private_sentiment: str                     # positive|neutral|negative
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SocialEdge(SQLModel, table=True):
    """
    Directed follow relationship between two SocialPersonas.

    follower_id follows following_id.
    Weight 0–1 reflects connection strength (computed from attribute overlap
    and cultural homophily parameters at graph-build time).
    """
    __tablename__ = "socialedge"
    follower_id: uuid.UUID = Field(foreign_key="socialpersona.id", primary_key=True)
    following_id: uuid.UUID = Field(foreign_key="socialpersona.id", primary_key=True)
    weight: float = 0.5
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Meme(SQLModel, table=True):
    """
    A meme in the country-specific meme library.

    Sourced from Facebook public pages/groups, X/Twitter, or manual upload.
    Tagged with topic keywords for matching against post content.
    Ranked by engagement score derived from source platform metrics.
    """
    __tablename__ = "meme"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    country: str = Field(index=True)        # ISO code, e.g. "eg"

    # Image — exactly one of these should be populated
    image_url: Optional[str] = None         # publicly hosted URL
    image_local_path: Optional[str] = None  # path relative to meme media root

    # Descriptive metadata
    title: Optional[str] = None
    description: str = ""                   # LLM-generated: what the meme is / means
    tags: list = Field(default_factory=list, sa_column=Column(JSON))  # topic tags e.g. ["economy","inflation"]
    cultural_context: Optional[str] = None  # free text: why Egyptians find this funny / relatable

    # Engagement from original source (raw counts)
    source_likes: int = 0
    source_shares: int = 0
    source_comments: int = 0
    engagement_score: float = 0.0           # normalized 0–1 across library, updated after each import batch

    # Provenance
    source_platform: str = "manual"         # facebook | twitter | manual
    source_url: Optional[str] = None        # original post URL
    source_page: Optional[str] = None       # page / account name

    # Memegen.link generation hints (LLM-filled during tagging)
    top_text_suggestion: Optional[str] = None
    bottom_text_suggestion: Optional[str] = None

    # Content safety
    content_flags: list = Field(default_factory=list, sa_column=Column(JSON))
    # flags: political | profanity | violence | sexual | hate_speech | sensitive
    is_safe: bool = True                    # False → excluded from feed

    # Lifecycle
    is_active: bool = True
    tagging_status: str = "pending"         # pending | complete | failed

    fetched_at: datetime = Field(default_factory=datetime.utcnow)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ValidationReport(SQLModel, table=True):
    __tablename__ = "validationreport"
    id: uuid.UUID = Field(default_factory=_uuid, primary_key=True)
    run_id: uuid.UUID = Field(foreign_key="simulationrun.id", unique=True)
    coverage_score: Optional[float] = None
    within_agent_consistency: Optional[float] = None
    inter_agent_variance: Optional[float] = None
    demographic_correlation_checks: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    parse_failure_rate: Optional[float] = None
    calibration_score: Optional[float] = None
    reliability_flag: Optional[str] = None  # high | moderate | low
    grounding_provenance: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=datetime.utcnow)
