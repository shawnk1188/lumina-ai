import pytest
from lumina.benchmark import BenchmarkStats, BenchmarkRunner, DEFAULT_PROMPTS
from lumina.schemas import BenchmarkPrompt, Difficulty


# --- Unit tests --------------------------------------------------------------

def test_benchmark_stats_basic():
    """Stats should compute correctly on a known dataset."""
    stats = BenchmarkStats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats.mean   == 3.0
    assert stats.median == 3.0
    assert stats.minimum == 1.0
    assert stats.maximum == 5.0


def test_benchmark_stats_p95():
    """p95 should be near the top of the sorted list."""
    values = list(range(1, 101))  # 1..100
    stats = BenchmarkStats(values)
    # 95th index of 100 items = value 95 or 96
    assert stats.p95 >= 95


def test_benchmark_stats_empty_raises():
    """Empty list should raise ValueError."""
    with pytest.raises(ValueError):
        BenchmarkStats([])


def test_default_prompts_valid():
    """Default prompts should all be valid BenchmarkPrompt instances."""
    assert len(DEFAULT_PROMPTS) > 0
    for prompt in DEFAULT_PROMPTS:
        assert isinstance(prompt, BenchmarkPrompt)
        assert len(prompt.text) > 0


def test_stats_to_dict_keys():
    """to_dict should contain all expected stat keys."""
    stats = BenchmarkStats([1.0, 2.0, 3.0])
    d = stats.to_dict()
    assert all(k in d for k in ["mean", "median", "p95", "stdev", "min", "max"])


# --- Integration test (requires Ollama) --------------------------------------

@pytest.mark.asyncio
async def test_benchmark_runner_single_model():
    """
    Run a minimal benchmark — 2 prompts, 2 runs each.
    Verifies the report structure and that stats are computed.
    """
    # Use just 2 prompts to keep the test fast
    mini_prompts = DEFAULT_PROMPTS[:2]

    runner = BenchmarkRunner(
        models=["llama3.2:3b"],
        prompts=mini_prompts,
        runs_per_prompt=2,
    )
    report = await runner.run()

    assert "results" in report
    assert "llama3.2:3b" in report["results"]

    model_data = report["results"]["llama3.2:3b"]
    assert model_data["summary"]["total_runs"] == 4  # 2 prompts × 2 runs
    assert model_data["summary"]["tokens_per_second"]["mean"] > 0

    print(f"\nMean tok/s: {model_data['summary']['tokens_per_second']['mean']}")
    print(f"p95 latency: {model_data['summary']['total_duration_s']['p95']}s")