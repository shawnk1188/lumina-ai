import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import print as rprint

from lumina.client import OllamaClient
from lumina.config import settings
from lumina.benchmark import BenchmarkRunner
from lumina.comparator import ModelComparator

# Typer creates a CLI app from Python functions + type hints.
# No argparse boilerplate — just annotate your functions.
app     = typer.Typer(
    name="lumina",
    help="Local LLM inference engine — private, fast, yours.",
    add_completion=False,
)
console = Console()

logging.basicConfig(level=settings.log_level)


def _run(coro):
    """Helper to run async functions from sync Typer commands."""
    return asyncio.get_event_loop().run_until_complete(coro)


# --- lumina run --------------------------------------------------------------

@app.command()
def run(
    prompt: str = typer.Argument(..., help="The prompt to send to the model."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name."),
    temperature: float = typer.Option(0.7, "--temp", "-t", help="Sampling temperature."),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt."),
):
    """Run a single inference call and print the result."""

    async def _run_inference():
        async with OllamaClient() as client:
            with console.status(f"[bold]Running {model or settings.default_model}...[/bold]"):
                result = await client.generate(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    system=system,
                )
        console.print(f"\n[bold green]Response:[/bold green]\n{result.text}")
        console.print(
            f"\n[dim]Model: {result.model} | "
            f"Tokens: {result.total_tokens} | "
            f"Speed: {result.tokens_per_second} tok/s | "
            f"Duration: {result.total_duration_s}s[/dim]"
        )

    _run(_run_inference())


# --- lumina bench ------------------------------------------------------------

@app.command()
def bench(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to benchmark."),
    runs: int = typer.Option(3, "--runs", "-r", help="Runs per prompt."),
    save: bool = typer.Option(True, "--save/--no-save", help="Save results to JSON."),
):
    """Run the benchmark suite and display a results table."""

    async def _run_bench():
        models = [model or settings.default_model]
        runner = BenchmarkRunner(models=models, runs_per_prompt=runs)

        with console.status("[bold]Running benchmark suite...[/bold]"):
            report = await runner.run()

        # Build a Rich table for clean terminal output
        table = Table(title="Lumina Benchmark Results", show_header=True)
        table.add_column("Model",    style="cyan")
        table.add_column("Mean tok/s",  justify="right")
        table.add_column("p95 tok/s",   justify="right")
        table.add_column("Mean dur (s)", justify="right")
        table.add_column("p95 dur (s)",  justify="right")
        table.add_column("Success",     justify="right")

        for mdl, data in report["results"].items():
            s = data["summary"]
            tps = s.get("tokens_per_second", {})
            dur = s.get("total_duration_s", {})
            table.add_row(
                mdl,
                str(tps.get("mean", "-")),
                str(tps.get("p95",  "-")),
                str(dur.get("mean", "-")),
                str(dur.get("p95",  "-")),
                f"{s['successful']}/{s['total_runs']}",
            )

        console.print(table)

        if save:
            path = runner.save(report)
            console.print(f"\n[dim]Results saved to: {path}[/dim]")

    _run(_run_bench())


# --- lumina compare ----------------------------------------------------------

@app.command()
def compare(
    models: Optional[list[str]] = typer.Option(None, "--model", "-m", help="Models to compare (repeat flag)."),
    runs: int = typer.Option(2, "--runs", "-r", help="Runs per prompt."),
):
    """Compare multiple models side by side."""

    async def _run_compare():
        target_models = models or [settings.default_model]
        comparator = ModelComparator(models=target_models, runs_per_prompt=runs)

        with console.status("[bold]Running model comparison...[/bold]"):
            report = await comparator.compare()

        table = Table(title="Model Comparison", show_header=True)
        table.add_column("Model",       style="cyan")
        table.add_column("RAM (GB)",    justify="right")
        table.add_column("Mean tok/s",  justify="right")
        table.add_column("p95 tok/s",   justify="right")
        table.add_column("Success %",   justify="right")

        for mdl, data in report["comparison"].items():
            perf = data["performance"]
            tps  = perf.get("tokens_per_second", {})
            table.add_row(
                mdl,
                str(data["memory_gb_estimated"]),
                str(tps.get("mean", "-")),
                str(tps.get("p95",  "-")),
                f"{perf['success_rate'] * 100:.0f}%",
            )

        console.print(table)
        path = comparator.save(report)
        console.print(f"\n[dim]Comparison saved to: {path}[/dim]")

    _run(_run_compare())


# --- lumina models -----------------------------------------------------------

@app.command()
def models():
    """List all models currently pulled in Ollama."""

    async def _list():
        async with OllamaClient() as client:
            pulled = await client.list_models()

        table = Table(title="Pulled Models", show_header=True)
        table.add_column("Name",     style="cyan")
        table.add_column("Size",     justify="right")
        table.add_column("Modified", justify="right")

        for m in pulled:
            size_gb = round(m.get("size", 0) / 1e9, 2)
            table.add_row(
                m["name"],
                f"{size_gb} GB",
                m.get("modified_at", "-")[:10],
            )

        console.print(table)

    _run(_list())


if __name__ == "__main__":
    app()