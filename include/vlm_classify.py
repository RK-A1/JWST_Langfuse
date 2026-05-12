"""
VLM image classification — pull images from DuckDB, classify with a local
Gemma model via Ollama (Langfuse-instrumented), write results to vlm_predictions.

Usage:
    python include/vlm_classify.py --n 50            # classify 50 photos
    python include/vlm_classify.py --n all           # classify all pending
    python include/vlm_classify.py --n 50 --only-labeled
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from langfuse import Langfuse, observe
from ollama import AsyncClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include.db import get_conn  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL = "gemma4:e2b"
MAX_CONCURRENCY = 4
HOST_IMAGES_DIR = Path(__file__).resolve().parent / "images"

LABELS = [
    "galaxy", "galaxy cluster", "nebula", "star", "star cluster",
    "solar system", "exoplanet", "protostellar disk", "deep field",
    "cosmology", "black hole", "observatory / engineering", "unclassified",
]

CLASSIFY_TOOL = {
    "type": "function",
    "function": {
        "name": "classify_jwst_image",
        "description": "Classify a JWST image into one canonical astronomical category.",
        "parameters": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": LABELS},
                "confidence": {
                    "type": "number", "minimum": 0, "maximum": 1,
                    "description": "Calibrated 0-1 confidence in the label.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "One concise sentence on why this label fits.",
                },
            },
            "required": ["label", "confidence", "reasoning"],
        },
    },
}

SYSTEM_PROMPT = (
    "You are an expert astrophysicist classifying images from the James Webb "
    "Space Telescope. Classify the image into exactly ONE of the canonical "
    "categories provided by the classify_jwst_image tool.\n\n"
    "Use 'observatory / engineering' for images of the telescope itself, "
    "mirrors, launch hardware, or NASA personnel. Use 'unclassified' only "
    "if you truly cannot determine the subject.\n\n"
    "Always respond by calling the classify_jwst_image tool."
)

langfuse = Langfuse()
client = AsyncClient()


def local_image_path(db_path: str) -> Path:
    """Remap Docker-style image_path stored in DB to host filesystem path."""
    return HOST_IMAGES_DIR / Path(db_path).name


@observe(as_type="generation", name="vlm-classify")
async def classify_image(photo_id: str, image_bytes: bytes) -> dict:
    response = await client.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Classify this JWST image.",
                "images": [image_bytes],
            },
        ],
        tools=[CLASSIFY_TOOL],
    )

    tool_calls = response.message.tool_calls or []
    if not tool_calls:
        raise RuntimeError(f"No tool call returned: {response.message.content!r}")
    raw = tool_calls[0].function.arguments
    result = {
        "label": raw.get("label", "unclassified"),
        "confidence": float(raw.get("confidence", 0.0)),
        "reasoning": raw.get("reasoning", ""),
    }

    langfuse.update_current_generation(
        input={"photo_id": photo_id, "prompt": "Classify this JWST image."},
        output=result,
        model=MODEL,
        usage_details={
            "input": response.prompt_eval_count or 0,
            "output": response.eval_count or 0,
        },
        metadata={"photo_id": photo_id},
    )
    return result


async def process_photo(
    photo_id: str, image_path: str, sem: asyncio.Semaphore
) -> dict | None:
    async with sem:
        path = local_image_path(image_path)
        if not path.exists():
            log.warning("Image not found on host: %s", path)
            return None
        try:
            image_bytes = path.read_bytes()
            result = await classify_image(photo_id, image_bytes)
            return {"photo_id": photo_id, **result, "model": MODEL}
        except Exception as exc:
            log.warning("Failed for %s: %s", photo_id, exc)
            return None


def fetch_pending(n: int | None, only_labeled: bool) -> list[tuple[str, str]]:
    """Photos that have an image but no row in vlm_predictions yet."""
    con = get_conn(read_only=True)
    where = ["v.photo_id IS NULL"]
    if only_labeled:
        where.append("p.canonical_label IS NOT NULL")
    sql = f"""
        SELECT p.photo_id, p.image_path
        FROM photos p
        LEFT JOIN vlm_predictions v USING (photo_id)
        WHERE {" AND ".join(where)}
        ORDER BY p.date_ingested DESC
    """
    if n is not None:
        sql += f" LIMIT {n}"
    rows = con.execute(sql).fetchall()
    con.close()
    return rows


def write_results(results: list[dict]) -> int:
    con = get_conn()
    inserted = 0
    for r in results:
        try:
            con.execute(
                """
                INSERT INTO vlm_predictions
                    (photo_id, predicted_label, confidence, reasoning, model)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (photo_id) DO UPDATE SET
                    predicted_label = excluded.predicted_label,
                    confidence      = excluded.confidence,
                    reasoning       = excluded.reasoning,
                    model           = excluded.model,
                    ts              = now()
                """,
                [r["photo_id"], r["label"], r["confidence"], r["reasoning"], r["model"]],
            )
            inserted += 1
        except Exception as exc:
            log.warning("Insert failed for %s: %s", r["photo_id"], exc)
    con.close()
    return inserted


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n", type=str, default="50",
        help="Number of photos to classify, or 'all'.",
    )
    parser.add_argument(
        "--only-labeled", action="store_true",
        help="Only classify photos with a canonical_label (for comparison).",
    )
    args = parser.parse_args()

    n = None if args.n == "all" else int(args.n)
    rows = fetch_pending(n, args.only_labeled)

    if not rows:
        log.info("Nothing to classify.")
        return

    log.info(
        "Classifying %d photos with %s (max %d in-flight)",
        len(rows), MODEL, MAX_CONCURRENCY,
    )

    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    tasks = [process_photo(pid, path, sem) for pid, path in rows]

    results: list[dict] = []
    for i, coro in enumerate(asyncio.as_completed(tasks), start=1):
        res = await coro
        if res is not None:
            results.append(res)
        if i % 10 == 0 or i == len(tasks):
            log.info("Progress: %d/%d", i, len(tasks))

    inserted = write_results(results)
    langfuse.flush()
    log.info("Done. Inserted %d / %d into vlm_predictions.", inserted, len(rows))


if __name__ == "__main__":
    asyncio.run(main())
