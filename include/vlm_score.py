"""
Push evaluation scores back to Langfuse — closes the eval loop.

For every JWST photo that has both a VLM prediction (vlm_predictions) and a
ground-truth label (photos.canonical_label), this script writes two scores
to the corresponding Langfuse trace:

    correctness                  1.0 if prediction == canonical, else 0.0
    confidence_calibration_error |confidence - correctness|

Also backfills the langfuse_trace_id column in DuckDB by listing traces
from Langfuse (filtered by name="vlm-classify") and joining on
metadata.photo_id. This makes the Streamlit page's "Open in Langfuse"
deep-links work for historical runs that pre-date trace_id capture.

Usage:
    python include/vlm_score.py             # score every matched trace
    python include/vlm_score.py --limit 100 # process first N traces only
    python include/vlm_score.py --dry-run   # report what would happen
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse.api.client import LangfuseAPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include.db import get_conn  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

TRACE_NAME = "vlm-classify"
PAGE_SIZE = 100


def fetch_traces(api: LangfuseAPI, limit: int | None) -> dict[str, str]:
    """Return {photo_id: trace_id} for all traces named TRACE_NAME."""
    out: dict[str, str] = {}
    page = 1
    while True:
        res = api.trace.list(name=TRACE_NAME, page=page, limit=PAGE_SIZE)
        for t in res.data:
            md = t.metadata or {}
            pid = md.get("photo_id") if isinstance(md, dict) else None
            if pid is not None:
                out[str(pid)] = t.id
        if len(res.data) < PAGE_SIZE:
            break
        if limit is not None and len(out) >= limit:
            break
        page += 1
    return out


def load_predictions() -> list[dict]:
    """Predictions joined with their canonical labels."""
    con = get_conn(read_only=True)
    rows = con.execute("""
        SELECT v.photo_id, v.predicted_label, v.confidence,
               p.canonical_label, v.langfuse_trace_id
        FROM vlm_predictions v
        JOIN photos p USING (photo_id)
        WHERE p.canonical_label IS NOT NULL
    """).fetchall()
    con.close()
    return [
        {
            "photo_id": r[0],
            "predicted_label": r[1],
            "confidence": r[2],
            "canonical_label": r[3],
            "existing_trace_id": r[4],
        }
        for r in rows
    ]


def update_trace_ids(mappings: list[tuple[str, str]]) -> int:
    """Bulk-update vlm_predictions.langfuse_trace_id."""
    if not mappings:
        return 0
    con = get_conn()
    con.executemany(
        "UPDATE vlm_predictions SET langfuse_trace_id = ? WHERE photo_id = ?",
        [(trace_id, photo_id) for photo_id, trace_id in mappings],
    )
    con.close()
    return len(mappings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N traces.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be scored without pushing.")
    args = parser.parse_args()

    api = LangfuseAPI(
        username=os.environ["LANGFUSE_PUBLIC_KEY"],
        password=os.environ["LANGFUSE_SECRET_KEY"],
        base_url=os.environ["LANGFUSE_HOST"],
    )
    langfuse = Langfuse()

    log.info("Listing Langfuse traces named %r...", TRACE_NAME)
    photo_to_trace = fetch_traces(api, args.limit)
    log.info("Found %d traces.", len(photo_to_trace))

    predictions = load_predictions()
    log.info("Found %d predictions with canonical labels.", len(predictions))

    # Backfill DB trace IDs for rows that don't have one yet
    backfills = [
        (p["photo_id"], photo_to_trace[p["photo_id"]])
        for p in predictions
        if p["existing_trace_id"] is None and p["photo_id"] in photo_to_trace
    ]
    if backfills and not args.dry_run:
        n = update_trace_ids(backfills)
        log.info("Backfilled langfuse_trace_id for %d photos.", n)
    elif backfills:
        log.info("[dry-run] would backfill %d trace IDs", len(backfills))

    # Push scores
    scored = 0
    skipped = 0
    for p in predictions:
        trace_id = photo_to_trace.get(p["photo_id"]) or p["existing_trace_id"]
        if trace_id is None:
            skipped += 1
            continue

        correct = float(p["predicted_label"] == p["canonical_label"])
        calibration_error = abs(p["confidence"] - correct)

        if args.dry_run:
            log.info(
                "[dry-run] %s → correctness=%.0f calib_err=%.2f",
                p["photo_id"], correct, calibration_error,
            )
            scored += 1
            continue

        langfuse.create_score(
            trace_id=trace_id,
            name="correctness",
            value=correct,
            data_type="NUMERIC",
            comment=f"canonical={p['canonical_label']} predicted={p['predicted_label']}",
        )
        langfuse.create_score(
            trace_id=trace_id,
            name="confidence_calibration_error",
            value=calibration_error,
            data_type="NUMERIC",
            comment=f"|confidence({p['confidence']:.2f}) - correctness({correct:.0f})|",
        )
        scored += 1

    if not args.dry_run:
        langfuse.flush()
    log.info("Pushed scores for %d traces (%d skipped, no matching trace).",
             scored, skipped)


if __name__ == "__main__":
    main()
