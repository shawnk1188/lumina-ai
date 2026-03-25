import pytest
from pydantic import ValidationError
from lumina.schemas import (
    SentimentResult, Sentiment,
    SummaryResult, QAResult,
    BenchmarkPrompt, Difficulty,
)
from lumina.parser import extract_json, parse_response, build_json_prompt, ParseError
from lumina.client import OllamaClient


# --- Unit tests (no LLM needed) ----------------------------------------------

def test_sentiment_valid():
    """Valid data should produce a SentimentResult."""
    result = SentimentResult(
        sentiment="positive",
        confidence=0.95,
        reasoning="The text uses clearly positive language."
    )
    assert result.sentiment == Sentiment.positive
    assert result.confidence == 0.95


def test_sentiment_confidence_out_of_range():
    """Confidence > 1.0 should raise ValidationError."""
    with pytest.raises(ValidationError):
        SentimentResult(
            sentiment="positive",
            confidence=1.5,
            reasoning="Too confident."
        )


def test_sentiment_confidence_rounded():
    """Confidence should be rounded to 2 decimal places."""
    result = SentimentResult(
        sentiment="neutral",
        confidence=0.8766666,
        reasoning="Rounded correctly by the validator."
    )
    assert result.confidence == 0.88


def test_extract_json_from_fenced_block():
    """Should extract JSON from a markdown code fence."""
    text = '```json\n{"sentiment": "positive"}\n```'
    assert extract_json(text) == '{"sentiment": "positive"}'


def test_extract_json_from_prose():
    """Should extract JSON embedded in prose."""
    text = 'Here is the result: {"answer": "42"} as requested.'
    assert extract_json(text) == '{"answer": "42"}'


def test_extract_json_no_json_raises():
    """Should raise ParseError if no JSON found."""
    with pytest.raises(ParseError):
        extract_json("There is no JSON here at all.")


def test_parse_response_valid():
    """Should parse valid JSON into a SentimentResult."""
    raw = '{"sentiment": "negative", "confidence": 0.8, "reasoning": "Clearly unhappy text."}'
    result = parse_response(SentimentResult, raw)
    assert result.sentiment == Sentiment.negative
    assert result.confidence == 0.8


def test_parse_response_invalid_schema_raises():
    """Missing required field should raise ParseError."""
    raw = '{"sentiment": "positive"}'
    with pytest.raises(ParseError, match="Schema validation failed"):
        parse_response(SentimentResult, raw)


def test_build_json_prompt_contains_fields():
    """Built prompt should mention all schema fields."""
    prompt = build_json_prompt(SentimentResult, "Analyse: I love this!")
    assert "sentiment" in prompt
    assert "confidence" in prompt
    assert "reasoning" in prompt


# --- Integration tests (requires Ollama running) -----------------------------

@pytest.mark.asyncio
async def test_generate_structured_sentiment():
    """LLM should return a valid SentimentResult for a clear positive text."""
    async with OllamaClient() as client:
        result = await client.generate_structured(
            schema=SentimentResult,
            task_prompt="Analyse the sentiment of: I absolutely love building this project!",
            model="llama3.2:3b",
        )
    assert isinstance(result, SentimentResult)
    assert result.sentiment in Sentiment
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.reasoning) >= 10
    print(f"\nSentiment: {result.sentiment} ({result.confidence})")
    print(f"Reasoning: {result.reasoning}")


@pytest.mark.asyncio
async def test_generate_structured_summary():
    """LLM should return a valid SummaryResult."""
    text = (
        "Python is a high-level programming language known for its simplicity. "
        "It supports multiple programming paradigms including procedural, "
        "object-oriented, and functional programming. Python is widely used "
        "in web development, data science, and artificial intelligence."
    )
    async with OllamaClient() as client:
        result = await client.generate_structured(
            schema=SummaryResult,
            task_prompt=f"Summarise this text: {text}",
            model="llama3.2:3b",
        )
    assert isinstance(result, SummaryResult)
    assert len(result.key_points) >= 1
    print(f"\nSummary: {result.summary}")
    print(f"Key points: {result.key_points}")