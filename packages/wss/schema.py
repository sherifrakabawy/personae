# SPDX-License-Identifier: AGPL-3.0-or-later
"""WorldStateSnapshot Pydantic schema — including segment-level sentiment."""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Segment sentiment
# ---------------------------------------------------------------------------

class TopicSentiment(BaseModel):
    """Sentiment toward a specific topic for a population segment."""
    sentiment: float = Field(
        ..., ge=-1.0, le=1.0,
        description="Directional sentiment: -1 (very negative) to +1 (very positive)"
    )
    intensity: str = Field(
        ..., description="How salient / emotionally charged: low | medium | high | very_high"
    )
    trend: Optional[str] = None  # rising | falling | stable


class SegmentEmotions(BaseModel):
    """
    Ambient emotional state of a population segment.
    Scores are 0.0 (absent) to 1.0 (dominant), not mutually exclusive.
    Based on Plutchik's primary emotions adapted for social research.
    """
    anger: float = Field(0.0, ge=0.0, le=1.0)
    anxiety: float = Field(0.0, ge=0.0, le=1.0)
    hope: float = Field(0.0, ge=0.0, le=1.0)
    resignation: float = Field(0.0, ge=0.0, le=1.0)
    trust_in_institutions: float = Field(0.0, ge=0.0, le=1.0)
    community_solidarity: float = Field(0.0, ge=0.0, le=1.0)
    economic_optimism: float = Field(0.0, ge=0.0, le=1.0)
    political_engagement: float = Field(0.0, ge=0.0, le=1.0)


class SegmentSentiment(BaseModel):
    """
    Current ambient sentiment for a specific demographic segment within a country.
    Segment key format: "{residence}_{age_band}" e.g. "urban_18_34", "rural_55plus"
    """
    segment_key: str
    segment_description: str  # human-readable label
    emotions: SegmentEmotions
    charged_topics: dict[str, TopicSentiment] = Field(
        default_factory=dict,
        description="Topics that are emotionally salient for this segment right now"
    )
    behavioural_posture: str = Field(
        ...,
        description=(
            "Overall disposition: activist | engaged | passive | withdrawn | resigned"
        )
    )
    narrative: str = Field(
        ...,
        description="1–2 sentence plain-language summary of this segment's current mood"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Data sources used: gdelt | reddit | newsapi | llm_synthesis | manual"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description=(
            "Confidence in this estimate. Low for segments with sparse digital signal "
            "(e.g. rural low-income in low-coverage countries)."
        )
    )
    freshness_hours: float = Field(
        0.0,
        description="Age of the underlying data in hours at snapshot time"
    )


# ---------------------------------------------------------------------------
# Country state — structural indicators + segment sentiment
# ---------------------------------------------------------------------------

class CountryState(BaseModel):
    # Structural economic indicators (quarterly / monthly cadence)
    inflation: Optional[float] = None
    unemployment: Optional[float] = None
    gini: Optional[float] = None
    gdp_growth: Optional[float] = None
    consumer_confidence: Optional[float] = None

    # Aggregate news signal (kept for backward compatibility)
    news_sentiment: Optional[float] = Field(
        None, ge=-1.0, le=1.0,
        description="Country-level aggregate news sentiment — coarse proxy only"
    )
    topic_salience: Optional[dict[str, float]] = Field(
        None,
        description="Google Trends–style topic salience scores"
    )

    # Segment-level sentiment — the meaningful signal
    segment_sentiments: dict[str, SegmentSentiment] = Field(
        default_factory=dict,
        description=(
            "Ambient sentiment per demographic segment. "
            "Key matches SegmentSentiment.segment_key."
        )
    )


class WorldStateSnapshot(BaseModel):
    id: Optional[str] = None
    created_at: datetime
    country_data: dict[str, CountryState]
