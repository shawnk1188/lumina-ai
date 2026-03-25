from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator


# --- Enums -------------------------------------------------------------------
# Enums constrain a field to a fixed set of values.
# If the LLM returns anything outside this set, Pydantic raises a
# ValidationError immediately — no silent bad data downstream.

class Sentiment(str, Enum):
    positive = "positive"
    neutral  = "neutral"
    negative = "negative"


class Difficulty(str, Enum):
    easy   = "easy"
    medium = "medium"
    hard   = "hard"


# --- Base schema -------------------------------------------------------------
# Every schema inherits from LuminaBase which inherits from Pydantic's
# BaseModel. This gives us one place to set shared config for all schemas.

class LuminaBase(BaseModel):
    class Config:
        # Strips extra fields the LLM might hallucinate instead of erroring.
        # "ignore" is safer than "forbid" for LLM outputs.
        extra = "ignore"
        # Lets you pass an ORM object or any object with attributes,
        # not just dicts. Good habit even if we don't use ORMs yet.
        from_attributes = True


# --- Schemas -----------------------------------------------------------------
# Each schema is a contract: "the LLM MUST return data shaped like this."
# Field(...) means required. Field(default=...) means optional.
# The description= parameter is used in Phase 5 to auto-build prompts.

class SentimentResult(LuminaBase):
    """Schema for sentiment analysis tasks."""
    sentiment: Sentiment = Field(
        ...,
        description="The sentiment of the input text."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0."
    )
    reasoning: str = Field(
        ...,
        min_length=10,
        description="One sentence explaining the sentiment."
    )

    @field_validator("sentiment", mode="before")
    @classmethod
    def normalise_sentiment(cls, v: str) -> str:
        """Lowercase before enum validation so 'Positive' == 'positive'."""
        if isinstance(v, str):
            return v.lower()
        return v

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 2)


class SummaryResult(LuminaBase):
    """Schema for text summarisation tasks."""
    summary: str = Field(
        ...,
        min_length=20,
        max_length=500,
        description="A concise summary of the input text."
    )
    key_points: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Up to 5 key bullet points."
    )
    word_count_estimate: int = Field(
        ...,
        gt=0,
        description="Estimated word count of the original text."
    )


class QAResult(LuminaBase):
    """Schema for question-answering tasks."""
    answer: str = Field(
        ...,
        min_length=5,
        description="Direct answer to the question."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0."
    )
    sources_needed: bool = Field(
        ...,
        description="True if external sources would improve this answer."
    )

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 2)


class BenchmarkPrompt(LuminaBase):
    """
    Schema for a single benchmark prompt entry.
    Used in Phase 3 to define the benchmark prompt dataset.
    """
    id: str = Field(..., description="Unique identifier for this prompt.")
    text: str = Field(..., min_length=5, description="The prompt text.")
    category: str = Field(..., description="Category label e.g. 'reasoning'.")
    difficulty: Difficulty = Field(..., description="Expected difficulty.")
    expected_tokens: int = Field(
        ...,
        gt=0,
        description="Rough expected completion token count."
    )


class BenchmarkResult(LuminaBase):
    """
    Schema for a single benchmark run result.
    Written to results/ as JSON in Phase 3.
    """
    prompt_id: str
    model: str
    tokens_per_second: float
    time_to_first_token_s: float
    total_duration_s: float
    prompt_tokens: int
    completion_tokens: int
    success: bool
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens