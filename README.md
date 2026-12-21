# Grading Exception
**Deployment Note:** Per the professor's approval, this project is being submitted without the website services actively running. Because of the limited submission timeframe, all live endpoint tests such as `/healthz` will fail. This is expected and should not be considered a project defect. Please refer to the demonstration video to verify that the services run correctly.

| | |
|---|---|
| **Video walkthrough** | https://youtu.be/t03gOuFN3Ns |
| **Repository** | https://github.com/reecegerhart/CST435Topic5 |
| **Author** | Reece Gerhart (individual submission) |

---

# TrioFormer — A Side-by-Side Transformer Inference Service

TrioFormer serves the three Transformer archetypes (**encoder**, **decoder**, **encoder–decoder**) behind one FastAPI service, runs the same input through all three, and records server-side latency for every call in Supabase. The point is to show which architecture fits which job, and what each costs to run, using small models built from scratch.

**Pitch.** A frontier LLM can do all three jobs, but you pay per token forever and cannot inspect it. For narrow, well-defined tasks, a tiny purpose-built model on a $0–$7/month instance can be cheaper, faster, and fully explainable. TrioFormer is a working demonstration of that trade-off, with the measurements stored in a database rather than asserted.

## Live deployment

| Tier | Platform | Status |
|---|---|---|
| **UI** (`ui/app.py`) | Streamlit Community Cloud | Not running at submission (see Grading Exception) |
| **API** (`api/main.py`) | Render.com (`render.yaml`) | Not running at submission |
| **Data** (`db/migrations/001_init.sql`) | Supabase Postgres | Not running at submission |

Deployment steps are in [`docs/DEPLOY.md`](docs/DEPLOY.md). Measured deployment behavior (cold start, server vs end-to-end latency) is in [`docs/DEPLOYMENT_REFLECTION.md`](docs/DEPLOYMENT_REFLECTION.md).

## Architecture

```
 Streamlit Cloud            Render.com (FastAPI)                  Supabase (Postgres)
┌────────────────┐  HTTPS  ┌───────────────────────────┐ service ┌────────────────────────────┐
│ ui/app.py      │ ──────► │ /encoder/classify         │  role   │ inferences                 │
│ 7 tabs, thin   │         │ /decoder/generate         │ ──────► │  model, input_sha256,      │
│ client, no ML  │         │ /encdec/transduce         │ INSERT  │  output, latency_ms, ts    │
│                │ ◄────── │ /compare  (all three)     │ BEFORE  │            │               │
│                │  JSON + │                           │ replying│            ▼               │
│                │  attn   │ time.perf_counter() around│         │ benchmarks (materialized   │
│                │         │ the forward pass only     │         │  view: n, median, p95,     │
└───────┬────────┘         │ /benchmarks (refresh view)│ ◄────── │  mean per model per minute)│
        │                  │ /healthz  /version        │ refresh └─────────────┬──────────────┘
        │  anon key, read-only                         │                       │
        └──────────────────────────────────────────────┼───────────────────────┘
          SELECT on `benchmarks` only (RLS: anon cannot read `inferences`)
```

**How the data layer carries the cost story.** The server measures latency around the forward pass, then writes one row per call to `inferences`. The `benchmarks` materialized view turns those rows into median / p95 / mean latency per model per minute, and the UI's **Latency History** tab charts that view. Cost claims therefore rest on recorded measurements, not estimates. The UI holds only the anon key, so it can read aggregates and nothing else.

## The three archetypes

All three models share the same hand-written blocks (`api/blocks.py`), the same 5-symbol vocabulary, and the same sequence length (8). Each is trained on the task its architecture is naturally suited to.

| | **Encoder** | **Decoder** | **Encoder–Decoder** |
|---|---|---|---|
| Endpoint | `POST /encoder/classify` | `POST /decoder/generate` | `POST /encdec/transduce` |
| Task | Is the sequence a palindrome? | Given the first half, generate the rest of the palindrome | Rewrite the sequence reversed |
| Attention | Bidirectional self-attention | Causal (masked) self-attention | Causal self-attention + cross-attention to the encoder |
| Native strength | Understanding a whole input at once | Open-ended generation, one token at a time | Mapping one sequence to a different sequence |
| Compute profile | One parallel pass | One pass per generated token | Encoder pass once, then one decoder pass per output token |
| Held-out result | 97.7% accuracy, 0.977 macro-F1 | 100% completion exact match | 100% reverse exact match |
| Training time (CPU) | 9.1 s | 11.4 s | 53.9 s |
| Representative real use case | Classification, tagging, search ranking | Chat, drafting, code completion | Translation, summarization, format conversion |

Training numbers come from `artifacts/metrics.json`. Server-side inference latency per endpoint is recorded in Supabase and shown on the **Latency History** tab; the encoder is the cheapest per call because it needs a single parallel pass, while the autoregressive models pay per output token.

### Archetype recommendation matrix

| If the job is... | Use | Why |
|---|---|---|
| Label or score a complete input | Encoder | Sees every position at once; one cheap pass |
| Produce free-form continuation | Decoder | Causal mask makes generation well defined |
| Convert input A into a different output B | Encoder–Decoder | Cross-attention lets each output step look back at the whole source |
| Tight latency or cost budget, narrow task | Small encoder | Fewest forward passes per request |
| Broad, open-ended task, low volume | Frontier LLM | Flexibility outweighs per-token cost |

## Latency and cost

- **Measured server-side.** Every model endpoint times only the forward pass (`latency_ms`) and logs it to Supabase before responding. `/compare` runs all three on one input and logs one row per model.
- **Two numbers, deliberately.** The UI also shows end-to-end time and cold-start delay, because server latency alone flatters the system (see the deployment reflection).
- **Cost shape.** A frontier LLM costs `tokens_in × price_in + tokens_out × price_out` per request, so cost scales linearly with traffic. TrioFormer costs a fixed monthly instance price ($0 on Render's free tier, a few dollars on a paid one), so its cost per request falls as traffic rises. `scripts/cost_compare.py` computes both and the break-even request volume from current published prices you supply.
- **Honest framing.** The break-even only means something for tasks the small model can actually do. TrioFormer's models do one toy task each; a frontier model does open-ended work. Cheap and narrow is not the same as a replacement.

## The hand-written Transformer block

`api/blocks.py` implements the embedding, sinusoidal positional encoding, multi-head self-attention, cross-attention, feed-forward network, and pre-norm encoder and decoder blocks without `nn.TransformerEncoderLayer`. Every tensor has an explicit shape annotation (`B` batch, `T` length, `D` d_model, `H` heads, `Dh` per-head width, `F` feed-forward width).

**Verification** (`tests/test_blocks.py`, `tests/test_parity.py`):
- Sinusoidal table values match the formula; attention rows sum to 1; `d_model` must divide by `n_heads`.
- Causal mask: a later token cannot change an earlier position's output.
- The encoder block is bidirectional; without positional encoding it is permutation-invariant.
- Cross-attention shapes are correct and a cross block refuses to run without encoder memory.
- **Parity with PyTorch:** weights are copied into `torch.nn.TransformerEncoderLayer(norm_first=True)` and the outputs match, for the block and for the full classifier. Under matched initialization the two reach comparable training loss.
- `python scripts/benchmark_vs_torch.py` trains both under identical weights and batch order and writes the comparison table to `docs/benchmark_vs_torch.md`.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/encoder/classify` | Palindrome classification with per-layer, per-head attention; optional `use_positional_encoding` ablation |
| `POST` | `/decoder/generate` | Complete a palindrome from a prefix |
| `POST` | `/encdec/transduce` | Reverse a sequence; returns cross-attention |
| `POST` | `/compare` | All three archetypes on one input |
| `GET` | `/benchmarks` | Refresh and return the latency materialized view |
| `GET` | `/healthz` | Reports model loader (per model) and Supabase client state; `degraded` if either is down |
| `GET` | `/version` | Git SHA, torch version, Supabase project ref |

Interactive docs are served at `/docs` (OpenAPI). Requests are validated by Pydantic (`shared/schemas.py`): symbols must be integers 1–5, sequences 2–16 long.

## Data layer (Supabase)

| Object | What it holds |
|---|---|
| `inferences` | `model`, `input_sha256`, `output` (jsonb), `latency_ms`, `created_at`. RLS enabled; anon key has no access |
| `benchmarks` | Materialized view: `n`, median, p95, mean latency per model per minute. Anon may `SELECT` |
| `refresh_benchmarks()` | Function that refreshes the view; executable by `service_role` only |

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/train_all.py                     # writes artifacts/*.pt (already committed)
pytest -q                                       # runs offline; live-Supabase test skips without creds

cp .env.example .env                            # SUPABASE_URL, SUPABASE_SERVICE_KEY, INPUT_HASH_SALT
cp ui/.streamlit/secrets.toml.example ui/.streamlit/secrets.toml
uvicorn api.main:app --reload --port 8000       # terminal 1
streamlit run ui/app.py                         # terminal 2
```

## Testing

The suite runs without cloud access: Supabase is replaced by an in-memory fake, and models fall back to a one-epoch train in a temp directory. It covers the hand-written blocks, PyTorch parity, model learning, every endpoint, schema validation, the UI client's cold-start handling, and the tier boundary (the UI imports no ML code, holds no service key, and its requirements exclude torch).

**Failure scenario with graceful handling** (`tests/test_failure.py`): when Supabase is unreachable, model endpoints still answer with `logged: false` instead of failing or pretending a row was written; `/benchmarks` returns 503 with a clear message; `/healthz` returns `degraded` rather than crashing.

## Model card

See [`MODEL_CARD.md`](MODEL_CARD.md) for architecture, data, metrics, intended use, and limitations.

## Ethical consideration — lowered bar, new responsibilities

**The lowered bar.** A student with a laptop can now train a Transformer, wrap it in an API, and host it free in an afternoon. Open tutorials, free tiers, and pretrained models removed the cost and gatekeeping that once limited who could ship this kind of tool. That is a real good, and it also means the checks expertise and expense used to provide no longer happen automatically.

**New responsibilities.**
- *Say what it is.* These are toy models on synthetic data. The UI shows failures as failures, and a heatmap is never presented as proof of correctness.
- *Measure honestly.* Report server-side and end-to-end latency, including cold starts.
- *Collect less.* Decide up front what is recorded and secure it with least-privilege keys.
- *Know the limits before pointing it at people.* A palindrome model must not be reused on text about real people without data review, evaluation, and consent.

**What `inferences` records, and what it does not.** It records the model name, a **salted SHA-256** of the input, the model's output, server-side latency, and a timestamp. It does **not** record the raw input, the caller's IP address, any user identity or session, or attention maps. The UI's anon key cannot read the table at all, only the aggregated view. One caveat: the input space is tiny (5 symbols), so an unsalted hash could be reversed by trying every input. That is why `INPUT_HASH_SALT` is a server-side secret. Hashing is pseudonymization, not anonymity.

**Christian-worldview reflection on stewardship.** Scripture frames capability as entrusted rather than owned: "it is required of stewards that they be found faithful" (1 Corinthians 4:2), and "everyone to whom much was given, of him much will be required" (Luke 12:48). A lowered bar hands powerful tools to more people with fewer guardrails, which raises the weight of faithfulness instead of lowering it. Concretely, that means telling the truth about what the tool can do (Ephesians 4:25), reporting the latency number that makes the work look worse ("a false balance is an abomination to the LORD, but a just weight is his delight," Proverbs 11:1), and storing only what is needed. Every row in the data layer belongs to someone, even behind a hash. Where this project deliberately records less, it chooses care over convenience. The full reflection is in [`docs/ETHICS.md`](docs/ETHICS.md) and [`docs/DEPLOYMENT_REFLECTION.md`](docs/DEPLOYMENT_REFLECTION.md).

## Individual contribution

Reece Gerhart completed this project individually: the hand-written Transformer blocks and PyTorch parity tests, the three trained models and training scripts, the FastAPI service and seven endpoints, the Supabase schema (table, materialized view, RLS), the seven-tab Streamlit client, the test suite, the benchmark and cost scripts, deployment configuration, and all documentation. Video walkthrough: https://youtu.be/t03gOuFN3Ns

## Project structure

```
├── README.md, MODEL_CARD.md
├── shared/        schemas.py (API contract), data.py (synthetic sequence generators)
├── api/           main.py (endpoints), blocks.py (hand-written Transformer), models.py,
│                  training.py, inference.py, parity.py (torch reference), db.py
├── ui/            app.py (7 tabs), api_client.py (cold-start aware client)
├── db/            migrations/001_init.sql, seed.py
├── scripts/       train_all.py, benchmark_vs_torch.py, cost_compare.py
├── artifacts/     encoder.pt, decoder.pt, encdec.pt, metrics.json
├── docs/          DEPLOY.md, DEPLOYMENT_REFLECTION.md, ETHICS.md
├── tests/         pytest suite
└── render.yaml    Render blueprint
```
