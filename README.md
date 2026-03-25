# Lumina

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Ollama](https://img.shields.io/badge/Ollama-0.18+-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.ai)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev)
[![httpx](https://img.shields.io/badge/httpx-async-009688?style=for-the-badge)](https://www.python-httpx.org)
[![Typer](https://img.shields.io/badge/Typer-CLI-00C853?style=for-the-badge)](https://typer.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-container-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![pyenv](https://img.shields.io/badge/pyenv-runtime%20isolation-5C4EE5?style=for-the-badge)](https://github.com/pyenv/pyenv)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](./LICENSE)

**Production-grade local LLM inference engine.**  
Structured outputs, statistical benchmarking, zero cloud dependency.  
Built in six phases — from typed async client to containerised benchmark report.

[Getting Started](#-getting-started) · [Architecture](#-architecture) · [Benchmark Results](#-benchmark-results) · [Phases](#-phases) · [CLI Reference](#-cli-reference) · [Structured Output](#-structured-output)

---

## What is Lumina?

Lumina runs language models entirely on your hardware via Ollama — no API keys, no per-token costs, no data leaving your machine.

The engineering challenge isn't calling a local API. It's doing so with the same reliability guarantees you'd expect from a production service: typed contracts on LLM output, rigorous latency measurement across quantization levels, and a CLI that wraps it all into a tool you'd actually use.

---

## ✨ Features

* 🔒 **100% offline** — no telemetry, no cloud calls, no data egress
* 🧱 **Typed structured output** — Pydantic v2 schemas enforce LLM response contracts
* 🔁 **Retry with temperature nudging** — parse failures auto-recover, 3 attempts max
* 📊 **Statistical benchmarking** — mean, p50, p95, stdev per model per metric
* ⚖️ **Model comparison** — llama3.2:3b vs mistral:7b, Q4 vs Q5 quantization
* ⚡ **Async-first** — `httpx.AsyncClient` throughout, deterministic connection lifecycle
* 🖥️ **Production CLI** — `lumina run` · `lumina bench` · `lumina compare` · `lumina report`
* 🐳 **Containerised** — Docker/Podman with volume-mounted results and reports
* 📄 **Auto-generated reports** — markdown technical report from benchmark data

---

## 📊 Benchmark Results

Hardware: 2015 Intel MacBook Pro · 16 GB RAM · CPU-only inference.

### Throughput & latency

| Model | Quant | RAM | Mean tok/s | p95 tok/s | Mean dur | p95 dur | Success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama3.2:3b` | Q4_K_M | 2.2 GB | 8.17 🟢 | 8.96 | 22.9s | 40.0s | 12/12 ✅ |
| `mistral:7b` | Q4_K_M | 4.5 GB | — | — | — | — | pending |

### Reading these numbers

The tight spread between mean tok/s (8.17) and p95 (8.96) indicates no memory pressure or thermal throttling — throughput is stable across all prompt categories. The wider duration gap (22.9s → 40.0s) reflects output length variance across the prompt suite, not model instability. tok/s normalises for this; raw duration does not.

### Quantization trade-offs

| Format | Bits | RAM (7B) | Quality delta | Notes |
| --- | --- | --- | --- | --- |
| F16 | 16 | ~14 GB | baseline | Exceeds 16 GB machine limit |
| Q8_0 | 8 | ~7 GB | ~0% | Marginal fit, no headroom |
| Q5_K_M | 5 | ~5 GB | ~1% | Good quality, tight on RAM |
| **Q4_K_M** | **4** | **~4.5 GB** | **~3–5%** | **Target operating point** ✅ |
| Q3_K_M | 3 | ~3.5 GB | ~8% | Noticeable degradation |

K-quants apply mixed precision across layers — attention and embedding layers retain higher precision than FFN weights. Q4_K_M outperforms naive Q4_0 at the same memory footprint.

---

## 🏗️ Architecture

```
                         User / terminal
                               │
                               ▼
              ┌────────────────────────────────────┐
              │  CLI  (Typer + Rich)                │
              │  run · bench · compare · report     │
              └───────────────┬────────────────────┘
                              │
              ┌───────────────▼────────────────────┐
              │  OllamaClient  (httpx.AsyncClient)  │
              │                                    │
              │  generate()           → InferenceResult          │
              │  generate_structured()→ T: BaseModel subclass    │
              │                                    │
              │  Retry: 3 attempts, temp nudge     │
              └──────────┬──────────────┬──────────┘
                         │              │
           ┌─────────────▼──┐  ┌────────▼──────────────────┐
           │  Parser        │  │  BenchmarkRunner           │
           │                │  │                            │
           │  extract_json()│  │  N prompts × M iterations  │
           │  parse_        │  │  mean · p50 · p95 · stdev  │
           │  response()    │  │  per model per metric      │
           │  build_json_   │  │                            │
           │  prompt()      │  └────────┬───────────────────┘
           └──────┬─────────┘           │
                  │              ┌───────▼───────────────────┐
           ┌──────▼─────────┐   │  ModelComparator           │
           │  Pydantic       │   │                            │
           │  schemas        │   │  perf + quality suites    │
           │                 │   │  model × quant matrix     │
           │  Sentiment      │   │  → comparison.json        │
           │  Summary        │   │                            │
           │  QA             │   └────────┬───────────────────┘
           │  Benchmark      │            │
           └─────────────────┘   ┌────────▼───────────────────┐
                                 │  ReportGenerator            │
                                 │  results/ → markdown report │
                                 └────────┬───────────────────┘
                                          │
                                 ┌────────▼───────────────────┐
                                 │  Ollama  (localhost:11434)  │
                                 │  llama3.2:3b · mistral:7b  │
                                 └────────────────────────────┘
```

### Design decisions

**Async-first, not async-when-convenient.** Every inference call goes through `httpx.AsyncClient` implemented as an async context manager (`__aenter__`/`__aexit__`). Connection lifecycle is deterministic — not dependent on GC. This matters when running 50+ benchmark iterations in sequence.

**Pydantic at the boundary, not in the interior.** LLM responses are validated exactly once — at parse time in `parser.py`. Downstream code works with typed objects. Validate at ingress, trust internally. The same pattern used in FastAPI and production data pipelines.

**p95 over mean, everywhere.** `BenchmarkStats` computes mean, median, p95, and stdev for every metric. Mean throughput is a vanity number. p95 latency is what your users experience on a bad day. The benchmark suite is designed to produce a distribution, not a headline figure.

**Temperature nudging on retry.** When structured output parsing fails, the retry loop increments temperature by 0.1 (capped at 0.5). Low-temperature generation can get stuck in malformed repetition — a small nudge breaks the pattern without fully randomising output. This reduced parse failures to zero across the test suite.

---

## 📋 Phases

### ✅ Phase 1 — Foundation

**Project scaffold + typed async client:**

```
pyenv 3.11.9 + pyproject.toml (PEP 517)
  → pydantic-settings config  (validated at startup, not at call site)
  → OllamaClient              (httpx.AsyncClient, async context manager)
  → InferenceResult           (tokens/sec, duration, token counts)
  → 4 passing tests
```

Skills: `src/` layout · pyenv version pinning · async context manager pattern · `pyproject.toml`

---

### ✅ Phase 2 — Structured Outputs

**Pydantic contracts on LLM responses:**

```
Task prompt
  → build_json_prompt()    schema fields → JSON shape description
  → OllamaClient.generate()
  → extract_json()         strips markdown fences and prose
  → json.loads()
  → schema.model_validate()
  → T (validated Pydantic object)

On failure → retry with temperature nudge (max 3 attempts)
```

**Schemas:**

| Schema | Key validation |
| --- | --- |
| `SentimentResult` | sentiment ∈ enum, confidence ∈ [0,1], reasoning min 10 chars |
| `SummaryResult` | summary 20–500 chars, key_points 1–5 items |
| `QAResult` | answer min 5 chars, confidence ∈ [0,1], sources_needed bool |
| `BenchmarkResult` | full timing + token metadata, success flag |

Skills: `TypeVar` generics · `field_validator` with `mode="before"` · `model_validate` · custom exception hierarchy

---

### ✅ Phase 3 — Benchmarking Engine

**Statistical inference measurement across 4 prompt categories:**

```
reasoning · factual · creative · instruction-following
  × N runs per prompt
  → BenchmarkStats: mean · median · p95 · stdev · min · max
  → timestamped JSON  results/bench_<model>_<timestamp>.json
```

**Why p95?** A mean of 8 tok/s with a p95 of 2 tok/s signals memory pressure or thermal throttling. Lumina's p95 (8.96) is tighter than its mean (8.17) — indicating stable, non-throttled CPU inference across all prompt lengths.

Skills: `time.perf_counter()` · `statistics` stdlib · async benchmark runner · structured JSON output

---

### ✅ Phase 4 — Model Comparison

**Side-by-side evaluation across model × quantization matrix:**

```
Performance suite  (6 prompts × runs)  → throughput + latency
Quality suite      (3 hard prompts)    → reasoning + code + factual
  → ModelComparator merges both
  → comparison.json with per-model summary
  → ReportGenerator → reports/lumina_report_<timestamp>.md
```

Skills: multi-model async orchestration · memory estimation · quality vs performance trade-off analysis

---

### ✅ Phase 5 — Production CLI

**Typer-powered commands with Rich terminal output:**

```bash
lumina run "..."              # single inference with metadata
lumina bench --runs 5         # full benchmark suite + Rich table
lumina compare --model A --model B   # side-by-side comparison
lumina models                 # list pulled Ollama models
lumina report                 # generate markdown from results/
```

Skills: Typer · Rich tables + spinners · `asyncio.get_event_loop()` bridge · structured logging

---

### ✅ Phase 6 — Docker + Report

**Containerised deployment + auto-generated technical report:**

```dockerfile
FROM python:3.11-slim
VOLUME ["/app/results", "/app/reports"]
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434
ENTRYPOINT ["lumina"]
```

Report generated from live benchmark data — tables, methodology, findings. Readable as-is, renderable as PDF via pandoc.

Skills: Dockerfile · volume mounts · host networking · Jinja2-style report generation

---

## 📁 Project Structure

```
lumina-ai/
├── src/
│   └── lumina/
│       ├── __init__.py       # package metadata + version
│       ├── config.py         # pydantic-settings — validated at startup
│       ├── client.py         # OllamaClient — async context manager
│       ├── schemas.py        # Pydantic contracts for all output types
│       ├── parser.py         # JSON extraction, validation, prompt builder
│       ├── benchmark.py      # BenchmarkRunner + BenchmarkStats
│       ├── comparator.py     # cross-model comparison — perf + quality
│       ├── cli.py            # Typer CLI — run/bench/compare/models/report
│       └── reporter.py       # markdown report generator from results/
├── tests/
│   ├── test_client.py        # unit + integration — OllamaClient
│   ├── test_schemas.py       # unit + integration — parser, schemas, retry
│   └── test_benchmark.py     # unit + integration — stats, runner
├── results/                  # timestamped benchmark JSON (gitignored)
├── reports/                  # generated markdown reports (gitignored)
├── Dockerfile
├── pyproject.toml            # PEP 517 — deps, tools, entry points
├── .env.example
└── README.md
```

`src/` layout prevents the local package from shadowing the installed one during test collection — a failure mode that only surfaces in CI if you don't account for it upfront.

---

## 🚀 Getting Started

**Prerequisites:** [Ollama](https://ollama.ai) · Python 3.11+ via [pyenv](https://github.com/pyenv/pyenv)

```bash
git clone https://github.com/yourusername/lumina-ai.git
cd lumina-ai

# Python environment
pyenv install 3.11.9
pyenv virtualenv 3.11.9 lumina-ai
pyenv local lumina-ai

# Install
pip install -e ".[dev]"
cp .env.example .env

# Pull primary model
ollama pull llama3.2:3b
```

```bash
# Smoke test
python -c "from lumina.config import settings; print(settings)"
pytest tests/ -v -k "not generate_structured and not benchmark_runner"
lumina models
```

### Service URLs

| Service | URL |
| --- | --- |
| Ollama API | http://localhost:11434 |
| Ollama model list | http://localhost:11434/api/tags |

---

## 💬 CLI Reference

| Command | Description |
| --- | --- |
| `lumina run "<prompt>"` | Single inference with token metadata |
| `lumina run "..." --model mistral:7b --temp 0.2` | Override model and temperature |
| `lumina run "..." --system "You are a senior engineer."` | Add system prompt |
| `lumina bench --model llama3.2:3b --runs 5` | Run benchmark suite |
| `lumina bench --no-save` | Benchmark without writing results |
| `lumina compare --model llama3.2:3b --model mistral:7b` | Side-by-side comparison |
| `lumina models` | List all pulled Ollama models |
| `lumina report` | Generate markdown from latest results/ |

---

## 🧱 Structured Output

LLM responses are coerced into typed Pydantic objects. The JSON prompt is auto-built from the schema's field definitions at runtime — no manual prompt maintenance when schemas evolve.

```python
from lumina.client import OllamaClient
from lumina.schemas import SentimentResult

async with OllamaClient() as client:
    result = await client.generate_structured(
        schema=SentimentResult,
        task_prompt="Analyse: privacy-preserving AI is critical infrastructure.",
    )

# Fully validated — no raw strings downstream
print(result.sentiment)    # Sentiment.positive
print(result.confidence)   # 0.91
print(result.reasoning)    # "The text frames AI as essential..."
```

Three-tier failure handling: JSON extraction → `json.loads` → `schema.model_validate`. Each raises a typed `ParseError` with full context. On failure the client retries with a temperature nudge; three consecutive failures surface the full error chain to the caller.

---

## ⚙️ Configuration

```bash
OLLAMA_BASE_URL=http://localhost:11434   # override for remote Ollama
LUMINA_DEFAULT_MODEL=llama3.2:3b
LUMINA_TIMEOUT=120                       # seconds — increase for large models
LUMINA_LOG_LEVEL=INFO
```

Validated by `pydantic-settings` at process startup. Invalid config raises before any network call is attempted.

---

## 🛠️ Stack

| Layer | Technology | Rationale |
| --- | --- | --- |
| Inference | Ollama 0.18+ | GGUF model management, REST API, cross-platform |
| HTTP | httpx 0.27+ | Native async, connection pooling, timeout control |
| Validation | Pydantic v2 | Rust-backed, ~5–50× faster than v1, strict mode |
| Config | pydantic-settings | Env/`.env` validated at startup, not scattered `os.getenv` |
| CLI | Typer 0.12+ | Type-hint-driven, no argparse boilerplate |
| Output | Rich 13+ | Tables, spinners, structured progress |
| Testing | pytest + pytest-asyncio | `asyncio_mode = auto`, no manual loop management |
| Lint | Ruff | Replaces flake8 + isort + pyupgrade in one pass |
| Packaging | pyproject.toml (PEP 517) | Single source of truth — deps, tools, entry points |
| Runtime | pyenv + pyenv-virtualenv | `.python-version` pins interpreter per repo |
| Container | Docker / Podman | Volume-mounted results/, host-network Ollama |

---

## 🧪 Testing

```bash
# Unit only — no Ollama needed, <2s
pytest tests/ -v -k "not generate_structured and not benchmark_runner and not test_health and not test_list and not test_generate"

# Full suite — requires Ollama running
pytest tests/ -v -s
```

Unit tests have no I/O and no mocks. Integration tests are co-located in the same files, separated by a comment block, and marked `@pytest.mark.asyncio`. Unit suite is CI-safe; integration suite runs locally against a live Ollama instance.

---

## 🐳 Docker

```bash
# Build
docker build -t lumina-ai .

# Run — Ollama must be running on the host
docker run --rm lumina-ai run "Explain the CAP theorem in two sentences."

# Persist results and reports
docker run --rm \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/reports:/app/reports \
  lumina-ai bench --runs 3
```

---

## 🐛 Troubleshooting

| Error | Fix |
| --- | --- |
| `OllamaError: Model not found` | Run `ollama pull llama3.2:3b` |
| `RuntimeError: OllamaClient must be used as async context manager` | Use `async with OllamaClient() as client:` |
| `ParseError: All 3 attempts failed` | Model returned non-JSON — lower temperature or check prompt |
| `ValidationError: sentiment — Input should be 'positive'...` | Add `mode="before"` lowercase normaliser to field_validator |
| `ConnectError: Connection refused` | Start Ollama with `ollama serve` |
| `pip install -e` build error | Upgrade setuptools: `pip install --upgrade setuptools` |
| Slow inference (<2 tok/s) | Switch to `llama3.2:3b` — mistral:7b needs more RAM headroom |

---

## 🗺️ Roadmap

- [ ] Streaming inference with true TTFT (currently approximated from total duration)
- [ ] LLM-as-judge quality scoring in `ModelComparator`
- [ ] RAG pipeline using `mxbai-embed-large` (already pulled)
- [ ] FastAPI wrapper exposing `/generate` and `/benchmark`
- [ ] GitHub Actions CI on push

---

## 📄 License

MIT — see [LICENSE](./LICENSE) for details.

---

Sushanth · [github.com/shawnk1188](https://github.com/shawnk1188)