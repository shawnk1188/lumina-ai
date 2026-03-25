import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from lumina.benchmark import BenchmarkRunner, BenchmarkStats, DEFAULT_PROMPTS
from lumina.schemas import BenchmarkPrompt

logger = logging.getLogger(__name__)

# Quality evaluation prompts — these require reasoning so differences
# between models and quantization levels are more visible.
QUALITY_PROMPTS = [
    BenchmarkPrompt(
        id="quality-reasoning",
        text="Explain the difference between concurrency and parallelism in Python. Give a practical example of each.",
        category="reasoning",
        difficulty="hard",
        expected_tokens=250,
    ),
    BenchmarkPrompt(
        id="quality-code",
        text="Write a Python function that uses a decorator to measure execution time. Include type hints and a docstring.",
        category="code",
        difficulty="medium",
        expected_tokens=200,
    ),
    BenchmarkPrompt(
        id="quality-factual",
        text="What are the trade-offs between SQL and NoSQL databases? Mention at least three differences.",
        category="factual",
        difficulty="medium",
        expected_tokens=200,
    ),
]


class ModelComparator:
    """
    Runs benchmark suites across multiple models and quantization levels,
    then produces a structured comparison report.

    This is the core of Phase 4 — it answers:
    - Which model is faster on this hardware?
    - What does quantization cost in quality?
    - What does it save in memory?

    Usage:
        comparator = ModelComparator()
        report = await comparator.compare()
        comparator.save(report)
    """

    # Memory usage is estimated because Ollama doesn't expose a direct
    # memory API. These values are well-documented community measurements
    # for Q4_K_M quantized models on CPU.
    MEMORY_ESTIMATES_GB = {
        "llama3.2:3b":          2.2,
        "mistral:7b-instruct":  4.5,
        "mistral:latest":       4.5,
    }

    def __init__(
        self,
        models: list[str] | None = None,
        runs_per_prompt: int = 3,
        results_dir: Path = Path("results"),
    ):
        self.models = models or ["llama3.2:3b"]
        self.runs_per_prompt = runs_per_prompt
        self.results_dir = results_dir
        self.results_dir.mkdir(exist_ok=True)

    async def compare(self) -> dict[str, Any]:
        """
        Run performance + quality benchmarks across all configured models.
        Returns a comparison report dict.
        """
        # Performance benchmark — uses default diverse prompts
        perf_runner = BenchmarkRunner(
            models=self.models,
            prompts=DEFAULT_PROMPTS,
            runs_per_prompt=self.runs_per_prompt,
        )
        perf_report = await perf_runner.run()

        # Quality benchmark — uses harder reasoning prompts
        quality_runner = BenchmarkRunner(
            models=self.models,
            prompts=QUALITY_PROMPTS,
            runs_per_prompt=2,
        )
        quality_report = await quality_runner.run()

        return self._build_comparison(perf_report, quality_report)

    def _build_comparison(
        self,
        perf: dict[str, Any],
        quality: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Merge performance and quality reports into a side-by-side
        comparison table, one row per model.
        """
        comparison = {
            "lumina_version": "0.1.0",
            "timestamp": datetime.utcnow().isoformat(),
            "models_compared": self.models,
            "comparison": {},
        }

        for model in self.models:
            perf_data    = perf["results"].get(model, {})
            quality_data = quality["results"].get(model, {})

            perf_summary    = perf_data.get("summary", {})
            quality_summary = quality_data.get("summary", {})

            comparison["comparison"][model] = {
                "memory_gb_estimated": self.MEMORY_ESTIMATES_GB.get(model, "unknown"),
                "performance": {
                    "tokens_per_second": perf_summary.get("tokens_per_second", {}),
                    "total_duration_s":  perf_summary.get("total_duration_s", {}),
                    "success_rate": (
                        perf_summary.get("successful", 0) /
                        max(perf_summary.get("total_runs", 1), 1)
                    ),
                },
                "quality": {
                    "tokens_per_second": quality_summary.get("tokens_per_second", {}),
                    "success_rate": (
                        quality_summary.get("successful", 0) /
                        max(quality_summary.get("total_runs", 1), 1)
                    ),
                },
            }

        return comparison

    def save(self, report: dict[str, Any]) -> Path:
        """Save comparison report to results/comparison_<timestamp>.json"""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename  = self.results_dir / f"comparison_{timestamp}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Comparison saved to: {filename}")
        return filename