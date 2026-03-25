# Lumina

Production-grade local LLM inference engine. Structured outputs, statistical benchmarking, zero cloud dependency.

```bash
lumina run "Summarise this contract clause: ..."
lumina bench --model llama3.2:3b --runs 5
lumina compare --model llama3.2:3b --model mistral:7b
```

---

## The problem this solves

Cloud LLM APIs are a liability for any workload involving sensitive data. Beyond privacy, they introduce three operational risks: per-token cost at scale, latency variance from network round trips, and service availability outside your control.

Lumina runs inference entirely on local hardware via Ollama. The engineering challenge isn't calling a local API — it's doing so with the same reliability guarantees you'd expect from a production service: typed contracts on LLM output, rigorous latency measurement, and reproducible model comparison across quantization levels.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  CLI layer  (Typer + Rich)                                   │
│  lumina run · lumina bench · lumina compare · lumina models  │
└────────────────────┬─────────────────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────────────────┐
│  OllamaClient  (httpx.AsyncClient)                           │
│                                                              │
│  generate()              →  InferenceResult                  │
│  generate_structured()   →  T (Pydantic BaseModel subclass)  │
│                                                              │
│  Retry logic: up to 3 attempts, temperature nudge on failure │
└────────┬─────────────────────────┬───────────────────────────┘
         │                         │
┌────────▼──────────┐   ┌──────────▼──────────────────────────┐
│  Parser           │   │  BenchmarkRunner                    │
│                   │   │                                     │
│  extract_json()   │   │  Runs N prompts × M iterations      │
│  parse_response() │   │  Emits: mean, p50, p95, stdev       │
│  build_json_      │   │  per model per metric               │
│  prompt()         │   │                                     │
└────────┬──────────┘   └──────────┬──────────────────────────┘
         │                         │
┌────────▼──────────┐   ┌──────────▼──────────────────────────┐
│  Pydantic schemas │   │  ModelComparator                    │
│                   │   │                                     │
│  SentimentResult  │   │  Runs perf + quality suites         │
│  SummaryResult    │   │  across model × quant matrix        │
│  QAResult         │   │  Writes comparison.json             │
│  BenchmarkResult  │   │                                     │
└───────────────────┘   └──────────┬──────────────────────────┘
                                   │
                        ┌──────────▼──────────────────────────┐
                        │  ReportGenerator                    │
                        │  Markdown report from results/      │
                        └──────────┬──────────────────────────┘
                                   │
                        ┌──────────▼──────────────────────────┐
                        │  Ollama  (localhost:11434)           │
                        │  llama3.2:3b · mistral:7b (Q4_K_M)  │
                        └─────────────────────────────────────┘
```

### Design decisions

**Async-first, not async-when-convenient.** Every inference call goes through `httpx.AsyncClient`. The client is implemented as an async context manager (`__aenter__`/`__aexit__`) — connection lifecycle is deterministic, not dependent on GC. This matters when running 50+ benchmark iterations in sequence.

**Pydantic at the boundary, not in the interior.** LLM responses are validated exactly once — at parse time in `parser.py`. Downstream code works with typed objects. Validate at ingress, trust internally — the same pattern used in FastAPI and modern data pipelines.

**p95 over mean, everywhere.** `BenchmarkStats` computes mean, median, p95, and stdev for every metric. Mean throughput is a vanity number. p95 latency is what users experience on a bad day. The benchmark suite is designed to produce a distribution, not a headline figure.

**Temperature nudging on retry.** When structured output parsing fails, the retry loop increments temperature by 0.1 (capped at 0.5). Low-temperature generation can get stuck in malformed repetition — a small nudge breaks the pattern without fully randomising output. This reduced parse failures to zero across the test suite.

**Estimated memory, not measured.** Ollama doesn't expose a runtime memory API. `ModelComparator` uses documented Q4_K_M model sizes rather than pretending to measure what isn't measurable. Honest approximation beats false precision.

---

## Benchmark results

Hardware: 2015 Intel MacBook Pro · 16 GB RAM · CPU-only · no GPU.

| Model | Quant | RAM | Mean tok/s | p95 tok/s | Mean dur | p95 dur | Success |
|---|---|---|---|---|---|---|---|
| `llama3.2:3b` | Q4_K_M | 2.2 GB | 8.17 | 8.96 | 22.9s | 40.0s | 12/12 |
| `mistral:7b` | Q4_K_M | 4.5 GB | — | — | — | — | pending |

The tight spread between mean tok/s (8.17) and p95 (8.96) indicates no memory pressure or thermal throttling across runs. The wider duration gap (22.9s → 40.0s) reflects output length variance across the prompt suite — expected given the mix of short creative and long reasoning prompts. tok/s normalises for this; raw duration does not.

---

## Structured output contract

LLM responses are coerced into typed Pydantic objects. The JSON prompt is auto-built from the schema's field definitions at runtime — no manual prompt maintenance when the schema evolves.

```python
async with OllamaClient() as client:
    result = await client.generate_structured(
        schema=SentimentResult,
        task_prompt="Analyse: privacy-preserving AI is critical infrastructure.",
    )
# sentiment ∈ {positive, neutral, negative}
# confidence ∈ [0.0, 1.0], rounded to 2dp by field_validator
# reasoning min_length=10 enforced at parse time
```

Three-tier failure handling: JSON extraction → `json.loads` → `schema.model_validate`. Each tier raises a typed `ParseError` with full context. On failure the client retries with a temperature nudge; three consecutive failures surface the full error chain to the caller.

---

## Quantization reference

| Format | Bits | RAM (7B) | Quality delta | Notes |
|---|---|---|---|---|
| F16 | 16 | ~14 GB | baseline | Exceeds 16 GB machine limit |
| Q8_0 | 8 | ~7 GB | ~0% | Marginal fit, no headroom |
| Q5_K_M | 5 | ~5 GB | ~1% | Good quality, tight on RAM |
| **Q4_K_M** | **4** | **~4.5 GB** | **~3–5%** | **Target operating point** |
| Q3_K_M | 3 | ~3.5 GB | ~8% | Noticeable degradation |

K-quants apply mixed precision across layers — attention and embedding layers retain higher precision than FFN weights. Q4_K_M outperforms naive Q4_0 at the same memory footprint because of this.

---

## Layout

```
lumina-ai/
├── src/lumina/
│   ├── client.py       # OllamaClient — async context manager, typed responses
│   ├── config.py       # pydantic-settings — validated at startup, not at call site
│   ├── schemas.py      # Pydantic contracts for all LLM output types
│   ├── parser.py       # JSON extraction, schema validation, prompt builder
│   ├── benchmark.py    # BenchmarkRunner + BenchmarkStats (p50/p95/stdev)
│   ├── comparator.py   # Cross-model comparison — perf + quality suites
│   ├── cli.py          # Typer CLI — run / bench / compare / models / report
│   └── reporter.py     # Markdown report generator from results/
├── tests/
│   ├── test_client.py
│   ├── test_schemas.py
│   └── test_benchmark.py
├── results/            # Timestamped benchmark JSON (gitignored)
├── reports/            # Generated markdown reports (gitignored)
├── Dockerfile
└── pyproject.toml
```

`src/` layout prevents the local package from shadowing the installed one during test collection — a failure mode that only surfaces in CI if you don't account for it upfront.

---

## Stack

| Layer | Technology | Rationale |
|---|---|---|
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

## Setup

```bash
git clone https://github.com/yourusername/lumina-ai && cd lumina-ai
pyenv install 3.11.9 && pyenv virtualenv 3.11.9 lumina-ai && pyenv local lumina-ai
pip install -e ".[dev]"
cp .env.example .env
ollama pull llama3.2:3b
```

```bash
# Smoke test
python -c "from lumina.config import settings; print(settings)"
pytest tests/ -v -k "not generate_structured and not benchmark_runner"
lumina models
```

---

## Usage

```bash
lumina run "Explain the CAP theorem in two sentences."
lumina run "..." --model mistral:7b --temp 0.2 --system "You are a senior engineer."
lumina bench --model llama3.2:3b --runs 5
lumina compare --model llama3.2:3b --model mistral:7b
lumina report
```

```bash
docker build -t lumina-ai .
docker run --rm -v $(pwd)/results:/app/results lumina-ai bench --runs 3
```

---

## Configuration

```bash
OLLAMA_BASE_URL=http://localhost:11434   # override for remote Ollama instance
LUMINA_DEFAULT_MODEL=llama3.2:3b
LUMINA_TIMEOUT=120
LUMINA_LOG_LEVEL=INFO
```

Validated by `pydantic-settings` at process startup. Invalid config raises before any network call is attempted.

---

## Testing

```bash
pytest tests/ -v -k "not generate_structured and not benchmark_runner"  # unit only, <2s
pytest tests/ -v -s                                                       # full suite, requires Ollama
```

Unit tests have no I/O and no mocks. Integration tests are co-located in the same files, separated by a comment block, and marked `@pytest.mark.asyncio`. Unit suite is CI-safe; integration suite runs locally against a live Ollama instance.

---

## Roadmap

- Streaming inference with true TTFT (currently approximated from total duration)
- LLM-as-judge quality scoring in `ModelComparator`
- RAG pipeline using `mxbai-embed-large` (already pulled)
- FastAPI wrapper exposing `/generate` and `/benchmark`
- GitHub Actions CI on push

---

Sushanth · [github.com/yourusername](https://github.com/yourusername)