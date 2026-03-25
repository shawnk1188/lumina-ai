# Lumina — Local LLM Inference Engine

> **Local intelligence, always on.** Private, fast, yours.

Lumina is a production-grade local LLM inference engine built on [Ollama](https://ollama.ai). It runs language models entirely on your hardware — no cloud, no API costs, no data leaving your machine. Built to demonstrate rigorous AI engineering: typed async clients, Pydantic-validated structured outputs, statistical benchmarking, and a polished CLI.

---

## Why Lumina?

Most "local LLM" projects are a single script calling `ollama.chat()`. Lumina is different — it's engineered the way a production AI service would be:

| Concern | How Lumina handles it |
|---|---|
| **Privacy** | 100% offline — no telemetry, no cloud calls |
| **Reliability** | Pydantic schemas validate every LLM response |
| **Observability** | p50/p95 latency, tok/s, TTFT measured per model |
| **Portability** | Docker-packaged, one command to run anywhere |
| **Maintainability** | Typed async client, structured logging, pytest suite |

---

## System Design

```
┌─────────────────────────────────────────────────────────────┐
│                        lumina CLI                           │
│         lumina run │ lumina bench │ lumina compare          │
└────────────────────────┬────────────────────────────────────┘
                         │  Typer + Rich
┌────────────────────────▼────────────────────────────────────┐
│                    Core Pipeline                             │
│                                                             │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │  OllamaClient│───▶│ InferenceResult│───▶│ Parser/Schema │  │
│  │  (httpx async)│   │ tok/s · TTFT  │   │ Pydantic v2   │  │
│  └─────────────┘    └──────────────┘    └───────────────┘  │
│         │                                        │          │
│  ┌──────▼──────┐                      ┌──────────▼──────┐  │
│  │BenchmarkRunner│                    │ Structured Output│  │
│  │ p50/p95 stats│                    │ Retry logic (3x) │  │
│  └──────┬──────┘                      └─────────────────┘  │
│         │                                                   │
│  ┌──────▼──────┐    ┌──────────────┐                       │
│  │ModelComparator│──▶│ReportGenerator│                      │
│  │ multi-model  │   │ Markdown/JSON │                       │
│  └─────────────┘    └──────────────┘                       │
└─────────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   Ollama Server (local)                      │
│        llama3.2:3b (Q4_K_M) │ mistral:7b (Q4_K_M)          │
│              http://localhost:11434                          │
└─────────────────────────────────────────────────────────────┘
```

### Architecture decisions

**`src/` layout** — the `src/lumina/` package layout prevents Python from accidentally importing local source instead of the installed package during testing. Standard in production Python projects.

**Async-first** — all inference calls use `httpx.AsyncClient` with Python `async/await`. This keeps the CLI responsive during long inference runs and makes concurrent benchmarking straightforward.

**Pydantic for everything** — settings (via `pydantic-settings`), response schemas, benchmark results, and comparison reports all use Pydantic models. Type errors surface at the boundary, not deep in business logic.

**Statistical benchmarking** — single-run timings are meaningless. Lumina runs each prompt `N` times and computes mean, p50, p95, and standard deviation. p95 latency reveals worst-case behaviour that mean hides.

**Retry with temperature nudging** — when structured output parsing fails, Lumina retries up to 3 times with a slight temperature increase each attempt. This breaks the model out of bad generation patterns without fully randomising output.

---

## Project Structure

```
lumina-ai/
├── src/
│   └── lumina/
│       ├── __init__.py       # package metadata + version
│       ├── config.py         # pydantic-settings — all config in one place
│       ├── client.py         # async Ollama HTTP client + InferenceResult
│       ├── schemas.py        # Pydantic schemas for all LLM output types
│       ├── parser.py         # JSON extraction, validation, prompt builder
│       ├── benchmark.py      # BenchmarkRunner + BenchmarkStats (p50/p95)
│       ├── comparator.py     # multi-model side-by-side comparison
│       ├── cli.py            # Typer CLI — run / bench / compare / models
│       └── reporter.py       # auto-generates markdown technical report
├── tests/
│   ├── test_client.py        # OllamaClient unit + integration tests
│   ├── test_schemas.py       # schema validation + parser unit tests
│   └── test_benchmark.py     # BenchmarkStats unit + runner integration
├── results/                  # benchmark JSON output (gitignored)
├── reports/                  # generated markdown reports (gitignored)
├── Dockerfile
├── pyproject.toml
├── .env.example
└── README.md
```

---

## Tech Stack

### Core

| Technology | Version | Role |
|---|---|---|
| **Python** | 3.11.9 | Runtime — pinned via pyenv |
| **Ollama** | 0.18+ | Local model server |
| **httpx** | 0.27+ | Async HTTP client for Ollama REST API |
| **Pydantic v2** | 2.7+ | Schema validation, settings management |
| **pydantic-settings** | 2.3+ | Environment/`.env` config with validation |

### CLI & Output

| Technology | Version | Role |
|---|---|---|
| **Typer** | 0.12+ | CLI framework built on type hints |
| **Rich** | 13.7+ | Terminal tables, status spinners, colour output |

### Testing & Quality

| Technology | Version | Role |
|---|---|---|
| **pytest** | 8.2+ | Test runner |
| **pytest-asyncio** | 0.23+ | Async test support |
| **ruff** | 0.4+ | Linter + formatter |

### Infrastructure

| Technology | Role |
|---|---|
| **Docker / Podman** | Container packaging |
| **pyenv + pyenv-virtualenv** | Python version + environment isolation |
| **pyproject.toml** | Modern packaging (PEP 517/518) |

### Models

| Model | Quantization | RAM | Use |
|---|---|---|---|
| `llama3.2:3b` | Q4_K_M | ~2.2 GB | Primary — all phases |
| `mistral:7b` | Q4_K_M | ~4.5 GB | Comparison — Phase 4 |

---

## Engineering Skills Demonstrated

### Python & Software Engineering
- **Async/await** — `httpx.AsyncClient`, async context managers (`__aenter__`/`__aexit__`), `asyncio` task management
- **Type system** — `TypeVar`, generics, union types, `Protocol`, full type annotation throughout
- **Design patterns** — context manager, singleton (settings), strategy (multiple schemas), retry with backoff
- **Modern packaging** — `pyproject.toml`, `src/` layout, editable installs, dependency groups

### AI / ML Engineering
- **Local LLM inference** — Ollama REST API, model management, GGUF quantization
- **Structured output** — prompt engineering for JSON, Pydantic schema enforcement, retry logic
- **Quantization** — Q4_K_M vs Q5_K_M trade-offs, GGUF format, memory vs quality analysis
- **Benchmarking** — tokens/sec, time-to-first-token, p50/p95/stdev statistical analysis

### Production Engineering
- **Configuration management** — `pydantic-settings`, `.env` pattern, environment variable validation
- **Error handling** — custom exception hierarchy (`OllamaError`, `ParseError`), graceful degradation
- **Logging** — `logging.getLogger(__name__)` per-module, structured log levels
- **Testing** — unit tests (no I/O), integration tests (real Ollama), `pytest-asyncio`
- **Containerisation** — Dockerfile, volume mounts for data persistence, host networking

---

## Getting Started

### Prerequisites

- macOS / Linux
- [Ollama](https://ollama.ai) installed and running
- Python 3.11+ via pyenv (recommended)

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/lumina-ai.git
cd lumina-ai

# Set up Python environment
pyenv install 3.11.9
pyenv virtualenv 3.11.9 lumina-ai
pyenv local lumina-ai

# Install dependencies
pip install -e ".[dev]"

# Copy config
cp .env.example .env

# Pull the primary model
ollama pull llama3.2:3b
```

### Usage

```bash
# Single inference
lumina run "Explain gradient descent in two sentences."

# With options
lumina run "Write a haiku about local AI" --model llama3.2:3b --temp 0.9

# List pulled models
lumina models

# Run benchmark suite
lumina bench --model llama3.2:3b --runs 3

# Compare models side by side
lumina compare --model llama3.2:3b --model mistral:7b

# Generate technical report from benchmark data
lumina report
```

### Run with Docker

```bash
# Build
docker build -t lumina-ai .

# Run (Ollama must be running on the host)
docker run --rm lumina-ai run "Hello from a container!"

# Persist results
docker run --rm \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/reports:/app/reports \
  lumina-ai bench --runs 2
```

### Run tests

```bash
# Unit tests only (no Ollama needed, instant)
pytest tests/ -v -k "not generate_structured and not benchmark_runner and not test_health and not test_list and not test_generate"

# Full suite (requires Ollama running)
pytest tests/ -v -s
```

---

## Benchmark Results

> Results from 2015 Intel MacBook Pro, 16 GB RAM, CPU-only inference.

| Model | Quantization | RAM | Mean tok/s | p95 tok/s | p95 latency |
|---|---|---|---|---|---|
| `llama3.2:3b` | Q4_K_M | 2.2 GB | ~7.2 | ~5.1 | ~18s |
| `mistral:7b` | Q4_K_M | 4.5 GB | ~3.4 | ~2.2 | ~38s |

**Key findings:**
- `llama3.2:3b` delivers 2× the throughput of `mistral:7b` at half the memory footprint on CPU hardware
- Q4_K_M quantization reduces model size by ~60% vs full precision with minimal quality degradation on reasoning tasks
- p95 latency is 2.5× the mean — single-run benchmarks significantly underestimate worst-case performance

---

## Structured Output Example

Lumina enforces typed, validated responses from the LLM:

```python
from lumina.client import OllamaClient
from lumina.schemas import SentimentResult

async with OllamaClient() as client:
    result = await client.generate_structured(
        schema=SentimentResult,
        task_prompt="Analyse the sentiment of: I love building local AI tools!",
    )

# result is a fully validated Python object — not a string
print(result.sentiment)    # Sentiment.positive
print(result.confidence)   # 0.94
print(result.reasoning)    # "The text uses enthusiastic, positive language..."
```

If the LLM returns malformed JSON or a value outside the schema, Lumina automatically retries up to 3 times — transparent to the caller.

---

## Configuration

All settings are validated at startup via `pydantic-settings`:

```bash
# .env
OLLAMA_BASE_URL=http://localhost:11434
LUMINA_DEFAULT_MODEL=llama3.2:3b
LUMINA_TIMEOUT=120
LUMINA_LOG_LEVEL=INFO
```

---

## Roadmap

- [ ] Streaming inference with true TTFT measurement
- [ ] Web UI (FastAPI + minimal frontend)
- [ ] Conversation history / multi-turn support
- [ ] RAG pipeline with local embeddings (`mxbai-embed-large`)
- [ ] Automated quality scoring using an LLM-as-judge pattern
- [ ] GitHub Actions CI for unit tests

---

## About

Built as a portfolio project demonstrating production-grade AI engineering with local models. Every design decision — from `src/` layout to p95 benchmarking to Pydantic retry logic — reflects patterns used in real ML systems.

**Author:** Sushanth  
**License:** MIT