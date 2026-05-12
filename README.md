# JWST + Langfuse: a reference pipeline for LLM observability on ClickHouse

**Author:** RK

A small, end-to-end worked example of instrumenting a vision-language model
with [Langfuse](https://langfuse.com) — and surfacing the resulting trace data
back to engineers. A local data pipeline classifies James Webb Space Telescope
imagery with both (a) a fine-tuned ResNet50 baseline and (b) a local Gemma
vision model via [Ollama](https://ollama.com). Every Gemma call is traced
through `@observe`, numeric evaluation scores are pushed back to Langfuse to
close the eval loop, and a Streamlit page deep-links every misclassification
to its underlying trace.

> **Why this exists.** Langfuse stores traces in [ClickHouse](https://clickhouse.com)
> for columnar, low-latency analytics over LLM workloads. This repo is a
> compact reference for what production instrumentation, evaluation, and
> debugging looks like on that stack — exactly the kind of demo a Solutions
> Architect would walk a customer through.

![Cat's Paw Nebula (NGC 6334) captured by Webb + Chandra](assets/example_nebula.jpg)
*Cat's Paw Nebula (NGC 6334) — Webb + Chandra. ResNet50 says **nebula** (correct). Gemma 5B says **nebula** with 95% confidence (also correct).*

---

## Architecture

```
                              ┌────────────────────────────────────────┐
                              │              Langfuse                  │
                              │  (managed cloud or self-hosted)        │
   include/vlm_classify.py    │                                        │
   ┌─────────────────────┐    │   ┌──────────────────────────────────┐ │
   │  @observe           │────┼──>│  Traces, generations, scores     │ │
   │   ollama.chat(...)  │    │   │  stored columnar in ClickHouse   │ │
   │   tool-use schema   │    │   └──────────────────────────────────┘ │
   └─────────────────────┘    │                ▲                       │
              │               │                │ create_score()        │
              ▼               │                │                       │
   ┌─────────────────────┐    │   ┌──────────────────────────────────┐ │
   │  DuckDB             │    │   │  /api/public/scores              │ │
   │  vlm_predictions    │<───┼───│  /api/public/traces              │ │
   │  + trace_id, lat,   │    │   └──────────────────────────────────┘ │
   │    tokens           │    └────────────────────────────────────────┘
   └─────────────────────┘                     ▲
              │                                │
              │       include/vlm_score.py ────┘  (closes the eval loop)
              ▼
   ┌─────────────────────┐
   │  Streamlit app      │  "Langfuse Traces" page:
   │  Per-trace deep     │   - latency p50/p95, token-economics
   │  links to UI        │   - confidence-calibration histogram
   └─────────────────────┘   - "Open in Langfuse →" on every failure
```

---

## Current status

| Metric | Count |
|--------|------:|
| Total photos | 4,342 |
| With embeddings | 4,333 |
| With predictions | 4,333 |
| Canonical (tag-based) labels | 979 |
| Langfuse traces (Gemma) | 110 |
| Evaluation scores pushed to Langfuse | 220 |

Best classifier: **ResNet50 fine-tuned** — 82.4% accuracy, 82.2% weighted F1.
Gemma 5B (local, via Ollama): **28.6% accuracy** at **92% reported confidence**
— a vivid miscalibration story that's hard to spot without trace-level
observability.

---

## The Langfuse-instrumented loop

The interesting code path is three files:

| File | Role |
|------|------|
| [`include/vlm_classify.py`](include/vlm_classify.py) | Async parallel classifier. `@observe` wraps every Ollama call — prompt, image, tool-call response, latency, and token usage land in Langfuse automatically. Stores the trace ID back in DuckDB so the Streamlit app can deep-link to it. |
| [`include/vlm_score.py`](include/vlm_score.py) | Closes the eval loop: lists traces via the Langfuse API, joins them to canonical labels via `metadata.photo_id`, and pushes back numeric `correctness` and `confidence_calibration_error` scores per trace. |
| [`app.py`](app.py) → **Langfuse Traces** page | Trace-economics panel (latency p50/p95, token totals), confidence-calibration histogram split by correct/incorrect, and an "Open in Langfuse →" button on every high-confidence failure. |

```bash
# 1. Classify N labelled photos with local Gemma (any vision-capable Ollama model works)
python include/vlm_classify.py --n 100 --only-labeled

# 2. Push correctness + calibration-error scores back to Langfuse
python include/vlm_score.py
```

### The Langfuse Traces page

![Trace economics: headline metrics + per-call latency distribution](assets/Langfuse1.png)
*Headline panel. Trace count, deep-linkable share, VLM correctness (with delta vs the ResNet baseline), and stated confidence — followed by latency p50/p95, total tokens, and a per-call latency histogram computed over the same rows visible in the Langfuse UI. In production this query would hit Langfuse's ClickHouse-backed `/metrics` API.*

![Confidence calibration histogram + per-class accuracy + confusion matrix](assets/Langfuse2.png)
*Calibration story. Stacked by correct/incorrect across confidence bins — a well-calibrated model puts the red bars on the left. Gemma instead reports 90–100% confidence on most of its mistakes. Below: per-class accuracy and a row-normalised confusion matrix.*

![High-confidence failures with Open-in-Langfuse deep links](assets/Langfuse3.png)
*The eval loop made tangible. Every miscalibrated failure renders as a card with the image, canonical vs predicted label, stated confidence, and an "Open in Langfuse →" button that jumps straight to the full trace — prompt, image, tool-call response, scores.*

### Swapping models

Change the `MODEL` constant in [`include/vlm_classify.py`](include/vlm_classify.py) to any
Ollama-served vision model (Gemma 3, LLaVA, MiniCPM-V, etc.). Or swap the
`ollama.AsyncClient` for `anthropic.AsyncAnthropic`, `openai.AsyncOpenAI`,
etc. — the `@observe` decorator pattern is provider-agnostic, and the
Streamlit page reads from DuckDB so it picks up whatever model you point at it.

---

## Stack

- **LLM observability:** [Langfuse](https://langfuse.com) (managed cloud) — `@observe` decorator, trace listing & scoring via `LangfuseAPI`
- **Trace storage:** Langfuse persists traces and scores in [ClickHouse](https://clickhouse.com) — that's what makes per-call analytics and the p50/p95 panel feasible at scale
- **VLM:** [Gemma](https://ai.google.dev/gemma) via [Ollama](https://ollama.com) with native tool-use for structured output
- **Pipeline orchestration:** Apache Airflow ([Astro CLI](https://docs.astronomer.io/astro/cli/overview))
- **Local data store:** DuckDB (single-writer, fits the laptop-scale demo)
- **Vision baseline:** PyTorch (MPS / Apple Silicon), ResNet50 `IMAGENET1K_V2` 2048-dim embeddings, XGBoost head + full fine-tune
- **App layer:** Streamlit + Plotly
- **Source data:** Flickr API, `nasawebbtelescope` account

---

## Quick start

**Prerequisites:** macOS (Apple Silicon), [Astro CLI](https://docs.astronomer.io/astro/cli/install-cli), Docker Desktop, Flickr API key, Ollama with a vision-capable Gemma pulled (`ollama pull gemma4:e2b`), Langfuse cloud (or self-hosted) project + keys.

```bash
# 1. Clone
git clone https://github.com/RK-A1/JWST_Langfuse.git && cd JWST_Langfuse

# 2. Configure secrets
cat > .env <<EOF
FLICKR_API_KEY=…
LANGFUSE_PUBLIC_KEY=pk-lf-…
LANGFUSE_SECRET_KEY=sk-lf-…
LANGFUSE_HOST=https://us.cloud.langfuse.com
EOF

# 3. Start Airflow (http://localhost:8080 — admin / admin)
astro dev start

# 4. Run the vision pipeline
astro dev run airflow dags trigger jwst_flickr_ingest
astro dev run airflow dags trigger jwst_feature_extraction
python include/tag_consolidation.py --apply
astro dev run airflow dags trigger jwst_train_classifiers

# 5. Run the Langfuse-instrumented VLM baseline
python include/vlm_classify.py --n 100 --only-labeled   # creates 100 traces
python include/vlm_score.py                             # pushes scores back

# 6. Explore
streamlit run app.py    # → http://localhost:8501 → "Langfuse Traces"
```

---

## Explorer app

The Streamlit app at [`app.py`](app.py) opens a read-only DuckDB connection and runs alongside Airflow.

| Page | What it shows |
|------|---------------|
| **Overview** | Photo, embedding, and label counts; label distribution charts; training run history |
| **Photo Browser** | Filterable, paginated image grid with a detail panel |
| **Similarity Search** | 8 most visually similar photos via cosine similarity over ResNet50 embeddings |
| **Model Performance** | Per-class accuracy and confusion matrix for the trained ResNet |
| **Langfuse Traces** | Trace economics (latency p50/p95, token totals), confidence-calibration histogram split by correct/incorrect, per-class accuracy (filtered to n≥5), row-normalised confusion matrix, and an **"Open in Langfuse →"** button on every high-confidence failure |

![JWST Explorer demo](assets/demo.gif)

---

## Project layout

```
app.py                         # Streamlit explorer app
dags/
  jwst_flickr_ingest.py        # download photos + run inference
  jwst_feature_extraction.py   # ResNet50 embeddings
  jwst_train_classifiers.py    # XGBoost + fine-tuned ResNet
include/
  db.py                        # DuckDB connection + schema (vlm_predictions w/ trace_id, latency_ms, tokens)
  tag_consolidation.py         # Flickr tags → canonical labels
  vlm_classify.py              # @observe-wrapped Gemma classifier
  vlm_score.py                 # backfills correctness + calibration scores to Langfuse
  images/                      # downloaded images (gitignored)
  models/                      # model checkpoints (gitignored)
  jwst.duckdb                  # database (gitignored)
assets/
  example_nebula.jpg           # sample image used in this README
  screenshot_overview.png      # individual page screenshots
  screenshot_browser.png
  screenshot_similarity.png
  demo.gif                     # animated demo used in this README
```

---

## Database schema

```sql
photos (photo_id, title, description, tags, image_path,
        date_taken, date_ingested,
        embedding FLOAT[],          -- 2048-dim ResNet50 vector
        canonical_label TEXT,       -- ground truth from tag consolidation
        predicted_label TEXT)       -- ResNet model output

training_runs (run_id, ts, model_type, accuracy, f1_score, model_path)

vlm_predictions (photo_id,
                 predicted_label, confidence, reasoning, model,
                 langfuse_trace_id,         -- deep-link to Langfuse trace
                 latency_ms,                -- wall-clock per Ollama call
                 input_tokens, output_tokens,
                 ts)
```

---

## Useful queries

```bash
# Photo counts by predicted class
duckdb include/jwst.duckdb \
  "SELECT predicted_label, count(*) n FROM photos GROUP BY 1 ORDER BY 2 DESC"

# ResNet accuracy vs ground truth
duckdb include/jwst.duckdb \
  "SELECT round(100.0 * sum(predicted_label = canonical_label) / count(*), 1) AS pct_match
   FROM photos WHERE canonical_label IS NOT NULL AND predicted_label IS NOT NULL"

# VLM token economics: total tokens spent on the Gemma baseline
duckdb include/jwst.duckdb \
  "SELECT model,
          count(*)                              AS calls,
          sum(input_tokens)                     AS in_tok,
          sum(output_tokens)                    AS out_tok,
          round(avg(latency_ms))                AS avg_latency_ms,
          round(quantile_cont(latency_ms, 0.95)) AS p95_latency_ms
   FROM vlm_predictions
   WHERE latency_ms IS NOT NULL
   GROUP BY model"
```
