# JWST Image Pipeline

**Author:** RK

A local pipeline that pulls James Webb Space Telescope photos from Flickr, extracts deep learning features, and trains image classifiers to categorise JWST imagery by subject type.

![Cat's Paw Nebula (NGC 6334) captured by Webb + Chandra](assets/example_nebula.jpg)
*Cat's Paw Nebula (NGC 6334) — Webb + Chandra. Classified: **nebula**.*

---

## Current status

| Metric | Count |
|--------|------:|
| Total photos | 4,342 |
| With embeddings | 4,333 |
| With predictions | 4,333 |
| Canonical (tag-based) labels | 979 |

Best model: **ResNet50 fine-tuned** — 82.4% accuracy, 82.2% weighted F1.

---

## What it does

1. **Ingest** — fetches all photo IDs from the NASA Webb Flickr account, diffs against what's already in DuckDB, and downloads only new photos
2. **Embed** — runs each image through ResNet50 to produce a 2048-dim feature vector
3. **Label** — maps Flickr tags to canonical subject classes (nebula, galaxy, star, etc.)
4. **Train** — fits an XGBoost classifier on the embeddings; also fine-tunes ResNet50 end-to-end
5. **Predict** — runs inference on new photos, storing predictions back to DuckDB
6. **Compare with a VLM** — classifies the same images with a local Gemma vision model (via Ollama), traces every call in [Langfuse](https://langfuse.com), and surfaces the head-to-head in the explorer app

Predictions with confidence below 0.6 are stored as `unclassified` rather than forced into a wrong class.

---

## VLM baseline + Langfuse observability

To sanity-check the trained ResNet against an off-the-shelf foundation model, every photo can also be classified by a vision-language model. Each call is wrapped in a Langfuse `@observe` decorator so prompt, image, response, latency, and token counts land in the trace tree automatically — useful for debugging confidence calibration, comparing models, and replaying failures.

```bash
# Classify N labelled photos with local Gemma via Ollama
python include/vlm_classify.py --n 100 --only-labeled
```

Headline result on the first 100 photos: **fine-tuned ResNet50 hits 82.4%; local Gemma 5B hits 28.6% — yet reports 92% average confidence.** The miscalibration jumps out instantly in the explorer's VLM Predictions page (stacked confidence histogram split by correct/incorrect).

Swap models trivially by changing the `MODEL` constant in `include/vlm_classify.py` — point it at any Ollama-served vision model (Gemma 3, LLaVA, MiniCPM-V), or replace the `ollama.AsyncClient` with `anthropic.AsyncAnthropic` to compare against Claude.

---

## Stack

- **Orchestration:** Apache Airflow ([Astro CLI](https://docs.astronomer.io/astro/cli/overview))
- **Storage:** DuckDB
- **ML:** PyTorch (MPS / Apple Silicon), XGBoost, scikit-learn
- **Features:** ResNet50 `IMAGENET1K_V2` — 2048-dim embeddings
- **VLM baseline:** Gemma via [Ollama](https://ollama.com) with [Langfuse](https://langfuse.com) tracing
- **Source:** Flickr API, `nasawebbtelescope` account

---

## Quick start

**Prerequisites:** macOS (Apple Silicon), [Astro CLI](https://docs.astronomer.io/astro/cli/install-cli), Docker Desktop, Flickr API key.

```bash
# 1. Clone
git clone https://github.com/RK-A1/JWST.git && cd JWST

# 2. Add your Flickr API key
echo "FLICKR_API_KEY=your_key_here" > .env

# 3. Start Airflow (http://localhost:8080 — admin / admin)
astro dev start

# 4. Run the pipeline in order
astro dev run airflow dags trigger jwst_flickr_ingest
astro dev run airflow dags trigger jwst_feature_extraction
python include/tag_consolidation.py --apply
astro dev run airflow dags trigger jwst_train_classifiers
```

Inference runs automatically at the end of each ingest.

---

## Explorer app

A Streamlit data browser for exploring the pipeline without touching the command line.

```bash
# Install dependencies (first time only)
pip install streamlit plotly duckdb pandas

streamlit run app.py
```

Opens at `http://localhost:8501`. Connects to `include/jwst.duckdb` in read-only mode and can run while Airflow is active.

| Page | What it shows |
|------|---------------|
| **Overview** | Photo, embedding, and label counts; label distribution charts; training run history |
| **Photo Browser** | Filterable, paginated image grid with a detail panel |
| **Similarity Search** | Finds the 8 most visually similar photos using cosine similarity over ResNet50 embeddings |
| **Model Performance** | Per-class accuracy bar chart and confusion matrix heatmap |
| **VLM Predictions** | Confidence calibration, per-class accuracy, row-normalised confusion matrix, and high-confidence disagreements for the Gemma baseline |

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
  db.py                        # DuckDB connection + schema
  tag_consolidation.py         # Flickr tags → canonical labels
  vlm_classify.py              # Gemma-via-Ollama VLM baseline w/ Langfuse tracing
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
        embedding FLOAT[],       -- 2048-dim ResNet50 vector
        canonical_label TEXT,    -- ground truth from tag consolidation
        predicted_label TEXT)    -- model output

training_runs (run_id, ts, model_type, accuracy, f1_score, model_path)
```

---

## Useful queries

```bash
# Photo counts by predicted class
duckdb include/jwst.duckdb \
  "SELECT predicted_label, count(*) n FROM photos GROUP BY 1 ORDER BY 2 DESC"

# Accuracy vs ground truth
duckdb include/jwst.duckdb \
  "SELECT round(100.0 * sum(predicted_label = canonical_label) / count(*), 1) AS pct_match
   FROM photos WHERE canonical_label IS NOT NULL AND predicted_label IS NOT NULL"
```
