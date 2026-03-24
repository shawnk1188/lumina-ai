import pytest
from lumina.client import OllamaClient, InferenceResult, OllamaError


@pytest.mark.asyncio
async def test_health_check():
    """Ollama server should be reachable."""
    async with OllamaClient() as client:
        healthy = await client.health_check()
    assert healthy, "Ollama is not running — start it with: ollama serve"


@pytest.mark.asyncio
async def test_list_models():
    """Should return at least one pulled model."""
    async with OllamaClient() as client:
        models = await client.list_models()
    assert len(models) > 0
    print(f"\nPulled models: {[m['name'] for m in models]}")


@pytest.mark.asyncio
async def test_generate_basic():
    """A simple inference call should return an InferenceResult."""
    async with OllamaClient() as client:
        result = await client.generate(
            prompt="Reply with exactly three words: hello from lumina",
            model="llama3.2:3b",
            temperature=0.0,
        )

    assert isinstance(result, InferenceResult)
    assert len(result.text) > 0
    assert result.tokens_per_second > 0
    assert result.total_duration_s > 0
    print(f"\n{result}")
    print(f"Response: {result.text}")


@pytest.mark.asyncio
async def test_invalid_model_raises():
    """Requesting a non-existent model should raise OllamaError."""
    async with OllamaClient() as client:
        with pytest.raises(OllamaError, match="not found"):
            await client.generate(
                prompt="test",
                model="this-model-does-not-exist:latest",
            )