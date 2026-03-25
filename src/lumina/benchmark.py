import asyncio
import json
import logging
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from lumina.client import OllamaClient
from lumina.config import settings
from lumina.schemas import BenchmarkPrompt, BenchmarkResult, Difficulty

logger = logging.getLogger(__name__)

# Default prompt dataset used when no custom prompts are provided.
# Covers four categories: reasoning, factual, creative, instruction-following.
# Designed to stress-test different aspects of the model.
DEFAULT_PROMPTS = [
    BenchmarkPrompt(
        id="reasoning-01",
        text="If a train travels at 60 mph for 2.5 hours, how far does it travel? Show your reasoning.",
        category="reasoning",
        difficulty=Difficulty.easy,
        expected_tokens=80,
    ),
    BenchmarkPrompt(
        id="reasoning-02",
        text="A bat and ball cost $1.10 total. The bat costs $1 more than the ball. How much does the ball cost? Explain step by step.",
        category="reasoning",
        difficulty=Difficulty.medium,
        expected_tokens=120,
    ),
    BenchmarkPrompt(
        id="factual-01",
        text="What is the difference between RAM and ROM? Give a concise technical explanation.",
        category="factual",
        difficulty=Difficulty.easy,
        expected_tokens=100,
    ),
    BenchmarkPrompt(
        id="factual-02",
        text="Explain how TCP/IP handshaking works in three steps.",
        category="factual",
        difficulty=Difficulty.medium,
        expected_tokens=150,
    ),
    BenchmarkPrompt(
        id="creative-01",
        text="Write a two-sentence story about an AI that discovers it enjoys silence.",
        category="creative",
        difficulty=Difficulty.easy,
        expected_tokens=60,
    ),
    BenchmarkPrompt(
        id="instruction-01",
        text="List five Python best practices for writing production-ready code. Use bullet points.",
        category="instruction",
        difficulty=Difficulty.medium,
        expected_tokens=200,
    ),
]


class BenchmarkStats:
    """
    Computes descriptive statistics over a list of float measurements.

    We use statistics from the standard library — no numpy needed.
    p95 is computed by sorting and indexing, which is accurate enough
    for small sample sizes (10–50 runs).
    """

    def __init__(self, values: list[float]):
        if not values:
            raise ValueError("Cannot compute stats on empty list.")
        self.values = sorted(values)

    @property
    def mean(self) -> float:
        return round(statistics.mean(self.values), 3)

    @property
    def median(self) -> float:
        """p50 — half of measurements are below this."""
        return round(statistics.median(self.values), 3)

    @property
    def p95(self) -> float:
        """
        p95 — 95% of measurements are below this value.
        In benchmarking, p95 reveals worst-case behaviour better than mean.
        A mean of 5 tok/s with p95 of 1.2 tok/s means occasional bad stalls.
        """
        idx = int(len(self.values) * 0.95)
        return round(self.values[min(idx, len(self.values) - 1)], 3)

    @property
    def stdev(self) -> float:
        """Standard deviation — 0 means perfectly consistent."""
        if len(self.values) < 2:
            return 0.0
        return round(statistics.stdev(self.values), 3)

    @property
    def minimum(self) -> float:
        return round(self.values[0], 3)

    @property
    def maximum(self) -> float:
        return round(self.values[-1], 3)

    def to_dict(self) -> dict[str, float]:
        return {
            "mean":   self.mean,
            "median": self.median,
            "p95":    self.p95,
            "stdev":  self.stdev,
            "min":    self.minimum,
            "max":    self.maximum,
        }


class BenchmarkRunner:
    """
    Runs a suite of prompts against one or more models and collects
    detailed timing and token metrics.

    Usage:
        runner = BenchmarkRunner(models=["llama3.2:3b"])
        report = await runner.run()
        runner.save(report)
    """

    def __init__(
        self,
        models: list[str] | None = None,
        prompts: list[BenchmarkPrompt] | None = None,
        runs_per_prompt: int = 3,
        results_dir: Path = Path("results"),
    ):
        # Default to the configured model if none specified
        self.models = models or [settings.default_model]
        self.prompts = prompts or DEFAULT_PROMPTS
        # Multiple runs per prompt lets us compute statistics,
        # single runs are meaningless for benchmarking.
        self.runs_per_prompt = runs_per_prompt
        self.results_dir = results_dir
        self.results_dir.mkdir(exist_ok=True)

    async def _run_single(
        self,
        client: OllamaClient,
        prompt: BenchmarkPrompt,
        model: str,
    ) -> BenchmarkResult:
        """
        Run one prompt against one model and return a BenchmarkResult.
        Catches all exceptions so one failure doesn't abort the suite.
        """
        try:
            # perf_counter gives sub-millisecond resolution —
            # essential for accurate TTFT measurement.
            started = time.perf_counter()
            result = await client.generate(
                prompt=prompt.text,
                model=model,
                temperature=0.0,  # Deterministic for fair comparison
            )
            elapsed = time.perf_counter() - started

            return BenchmarkResult(
                prompt_id=prompt.id,
                model=model,
                tokens_per_second=result.tokens_per_second,
                # Ollama doesn't expose TTFT directly in non-streaming mode.
                # We approximate it as total_duration / completion_tokens.
                # In Phase 5 we'll use streaming to get true TTFT.
                time_to_first_token_s=round(
                    elapsed / max(result.completion_tokens, 1), 4
                ),
                total_duration_s=elapsed,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                success=True,
            )

        except Exception as e:
            logger.error(f"Failed: {prompt.id} on {model}: {e}")
            return BenchmarkResult(
                prompt_id=prompt.id,
                model=model,
                tokens_per_second=0.0,
                time_to_first_token_s=0.0,
                total_duration_s=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                success=False,
                error=str(e),
            )

    async def run(self) -> dict[str, Any]:
        """
        Run the full benchmark suite and return a structured report dict.

        For each model:
          - Runs each prompt `runs_per_prompt` times
          - Computes stats (mean, p50, p95, stdev) across runs
          - Aggregates per-category breakdowns

        Returns a dict ready to be serialised to JSON.
        """
        report: dict[str, Any] = {
            "lumina_version": "0.1.0",
            "timestamp": datetime.utcnow().isoformat(),
            "config": {
                "runs_per_prompt": self.runs_per_prompt,
                "prompt_count": len(self.prompts),
                "models": self.models,
            },
            "results": {},
        }

        async with OllamaClient() as client:
            # Check server health before starting the suite
            if not await client.health_check():
                raise RuntimeError("Ollama server is not reachable.")

            for model in self.models:
                logger.info(f"Benchmarking model: {model}")
                model_results: list[BenchmarkResult] = []

                for prompt in self.prompts:
                    logger.info(f"  Running prompt: {prompt.id}")
                    run_results = []

                    for run_idx in range(self.runs_per_prompt):
                        logger.debug(
                            f"    Run {run_idx + 1}/{self.runs_per_prompt}"
                        )
                        result = await self._run_single(client, prompt, model)
                        run_results.append(result)
                        model_results.append(result)

                        # Small delay between runs — lets the model
                        # finish any internal cleanup before next call.
                        await asyncio.sleep(0.5)

                # Compute aggregate stats for this model
                successful = [r for r in model_results if r.success]
                if successful:
                    tps_stats  = BenchmarkStats(
                        [r.tokens_per_second for r in successful]
                    )
                    dur_stats  = BenchmarkStats(
                        [r.total_duration_s for r in successful]
                    )
                    ttft_stats = BenchmarkStats(
                        [r.time_to_first_token_s for r in successful]
                    )
                else:
                    tps_stats = dur_stats = ttft_stats = None

                report["results"][model] = {
                    "summary": {
                        "total_runs":    len(model_results),
                        "successful":    len(successful),
                        "failed":        len(model_results) - len(successful),
                        "tokens_per_second": tps_stats.to_dict() if tps_stats else {},
                        "total_duration_s":  dur_stats.to_dict() if dur_stats else {},
                        "time_to_first_token_s": ttft_stats.to_dict() if ttft_stats else {},
                    },
                    "raw": [
                        r.model_dump() for r in model_results
                    ],
                }

        return report

    def save(self, report: dict[str, Any]) -> Path:
        """
        Save the benchmark report as a timestamped JSON file in results/.

        Timestamped filenames mean you can run multiple benchmarks and
        keep all historical data — important for tracking regressions.
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        models_slug = "_vs_".join(
            m.replace(":", "-").replace(".", "-") for m in self.models
        )
        filename = self.results_dir / f"bench_{models_slug}_{timestamp}.json"

        with open(filename, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Benchmark saved to: {filename}")
        return filename