"""Image pipeline: one illustration per example sentence, plus a run record with times and cost.

Input:  assets/output/sentences.json (from verb_sentences.py), one row per verb sense.
        assets/input/image_prompts.json (optional): {"<id>": "<prompt>"} to replace a generated prompt.
Output: <media dir>/<id>.png                              the illustrations, named after the sentence id
        <media dir>/manifest.json                         id -> prompt, file, sha256, status (resumable)
        assets/output/sentences_with_images.json          sentences.json + image_* fields (the link)
        assets/output/runs/<run_id>/metrics.json          times and cost of this run, like
                                                          01-.../assets/example_runs/*.json

The media dir is WORDS_MEDIA_DIR from .env, else --media-dir, else assets/output/words_media.
A relative path is taken from this folder.

The images come from a Sana Endpoint (Module 1, lesson 02). Start the Endpoint from its template,
put BASE_URL and TOKEN into .env next to this file (or into Module 1's code/.env), then:

    uv run python image_pipeline.py --dry-run                 # prompts and plan, no network
    uv run python image_pipeline.py --limit 10 --gpu L40S     # 10 images (the homework's size)
    uv run python image_pipeline.py --gpu L40S --startup-s 240   # all sentences; resumes
    uv run python image_pipeline.py --force                   # regenerate even if unchanged

A finished image is reused when its prompt, seed and settings are unchanged, so a re-run only
generates what is new or changed. Stop the Endpoint when the run ends: it bills while RUNNING.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).parent
MODULE_CODE = HERE / "vendor"  # Module 1 helpers (Endpoint client, cost maths), copied from the course repo
sys.path.insert(0, str(MODULE_CODE))

import common  # noqa: E402
from image import ImageGenerator, request_id  # noqa: E402
from models import SANA  # noqa: E402

DEFAULT_SENTENCES = HERE / "assets" / "output" / "sentences.json"
DEFAULT_PROMPTS = HERE / "assets" / "input" / "image_prompts.json"
DEFAULT_OUT = HERE / "assets" / "output"
DEFAULT_MEDIA = DEFAULT_OUT / "words_media"
ENV_MEDIA_DIR = "WORDS_MEDIA_DIR"

STYLE_PREFIX = "A warm, friendly storybook illustration of this scene: "
STYLE_SUFFIX = (
    "Soft painterly colors, clear simple composition, one main subject, "
    "no text, no letters, no captions."
)
NEGATIVE_PROMPT = "text, letters, words, captions, watermark, logo, deformed hands, extra fingers"

# USD per GPU hour for the Endpoint's GPU, eu-north1, compute only. Prices change, and a
# preemptible price can change every 15 minutes: check Billing, or pass --price-per-hour.
PRICES = {
    "L40S": {"regular": 1.55, "preemptible": 0.75, "read": "2026-11-16"},
    "H100": {"regular": 4.50, "preemptible": 2.07, "read": "2026-11-15"},
    "H200": {"regular": 5.40, "preemptible": 2.48, "read": "2026-11-15"},
}

TRANSIENT_HTTP = {429, 502, 503, 504}
COST_COUNTS = (1, 10, 100, 1000)  # N for the projection; 1000 is the homework's N


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def build_prompt(entry: dict, overrides: dict[str, str] | None = None) -> str:
    """The prompt for one sentence: your override if there is one, else the English translation in a fixed style.

    The picture should show the meaning of the sentence, so the prompt uses the English
    translation, not the Turkish words. One style for every card keeps the deck consistent.
    """
    if overrides and overrides.get(entry["id"]):
        return overrides[entry["id"]].strip()
    scene = entry["translation_en"].strip()
    return f"{STYLE_PREFIX}{scene} {STYLE_SUFFIX}"


def default_env_file() -> Path:
    """The project's own .env if it holds an Endpoint URL, else Module 1's code/.env."""
    own = HERE / ".env"
    if "BASE_URL" in common.load_dotenv(own):
        return own
    return MODULE_CODE / ".env"


def media_dir_from(cli_value: str | None, env_file: str | Path | None = None) -> Path:
    """Where the images go: --media-dir, else WORDS_MEDIA_DIR in .env, else the default folder.

    Reads ./.env, then Module 1's code/.env (or only --env-file), then the environment.
    A relative path is taken from this folder, so the result doesn't depend on where you run.
    """
    value = cli_value
    if not value:
        files = [Path(env_file)] if env_file else [HERE / ".env", MODULE_CODE / ".env"]
        for path in files:
            value = value or common.load_dotenv(path).get(ENV_MEDIA_DIR)
        value = value or os.environ.get(ENV_MEDIA_DIR)
    if not value:
        return DEFAULT_MEDIA
    path = Path(value).expanduser()
    return path if path.is_absolute() else HERE / path


def media_prefix(media_dir: Path, out: Path) -> str:
    """image_path prefix: relative to the output folder when the images are inside it, else absolute."""
    try:
        return media_dir.relative_to(out).as_posix()
    except ValueError:
        return media_dir.as_posix()


def load_json(path: Path, default=None):
    if not path.is_file():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def select_entries(entries: list[dict], ids: list[str] | None, limit: int | None) -> list[dict]:
    """Entries to illustrate: only status ok, optionally the given ids, optionally the first N."""
    chosen = [e for e in entries if e.get("status", "ok") == "ok"]
    if ids:
        wanted = set(ids)
        missing = wanted - {e["id"] for e in chosen}
        if missing:
            raise SystemExit(f"Unknown or not-ok ids: {', '.join(sorted(missing))}")
        chosen = [e for e in chosen if e["id"] in wanted]
    return chosen[:limit] if limit else chosen


# ---------------------------------------------------------------------------
# Manifest: what was generated, resumable
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path, value) -> None:
    """Write JSON through a temp file, so a crash never leaves a half-written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def request_key(model: str, prompt: str, settings: dict) -> str:
    """Stable id of the generation request: same model, prompt, seed and settings, same key."""
    return request_id(model=model, prompt=prompt, **settings)


def is_done(record: dict | None, key: str, images_dir: Path) -> bool:
    return bool(
        record
        and record.get("status") == "ok"
        and record.get("request_id") == key
        and (images_dir / record["file"]).is_file()
    )


def asset_info(path: Path) -> dict:
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def is_transient(exc: Exception) -> bool:
    """Worth another try: the Endpoint was busy or unreachable, not the request being wrong."""
    cause = exc.__cause__ if isinstance(exc, RuntimeError) else exc
    if isinstance(cause, urllib.error.HTTPError):
        return cause.code in TRANSIENT_HTTP
    return isinstance(cause, urllib.error.URLError | TimeoutError | ConnectionError)


def generate_with_retries(gen, prompt, path, settings, *, retries, sleep=time.sleep) -> float:
    """Generate one image; return the seconds of the request that worked. Retries transient failures."""
    for attempt in range(retries + 1):
        try:
            gen.generate_image(prompt, out=path, **settings)
            return round(gen.last_s, 4)
        except Exception as exc:
            if attempt == retries or not is_transient(exc):
                raise
            sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def run_pipeline(
    entries: list[dict],
    gen,
    images_dir: Path,
    *,
    model: str,
    settings: dict,
    overrides: dict[str, str] | None = None,
    force: bool = False,
    retries: int = 2,
    sleep=time.sleep,
    log=print,
) -> dict:
    """Generate the missing images. Returns the run: latencies by id, assets, failures, cached ids.

    The manifest is saved after every image, so an interrupted run resumes where it stopped.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = images_dir / "manifest.json"
    manifest = load_json(manifest_path, default={})

    latencies: dict[str, float] = {}
    assets: list[dict] = []
    failures: list[dict] = []
    cached: list[str] = []

    for i, entry in enumerate(entries, 1):
        sid = entry["id"]
        prompt = build_prompt(entry, overrides)
        key = request_key(model, prompt, settings)
        file = f"{sid}.png"
        if not force and is_done(manifest.get(sid), key, images_dir):
            cached.append(sid)
            log(f"[{i}/{len(entries)}] {sid}: cached")
            continue
        try:
            latency = generate_with_retries(
                gen, prompt, images_dir / file, settings, retries=retries, sleep=sleep
            )
        except Exception as exc:
            failures.append({"id": sid, "error": str(exc)[:300]})
            manifest[sid] = {
                "id": sid, "status": "failed", "image_prompt": prompt, "request_id": key,
                "file": file, "error": str(exc)[:300],
            }
            write_json_atomic(manifest_path, manifest)
            log(f"[{i}/{len(entries)}] {sid}: FAILED {exc!r}")
            continue
        latencies[sid] = latency
        info = asset_info(images_dir / file)
        assets.append({"id": sid, "file": file, **info})
        manifest[sid] = {
            "id": sid, "status": "ok", "image_prompt": prompt, "request_id": key,
            "file": file, "model": model, "seed": settings["seed"], "size": settings["size"],
            "latency_s": latency, **info,
        }
        write_json_atomic(manifest_path, manifest)
        log(f"[{i}/{len(entries)}] {sid}: {latency:.2f} s")

    return {"latency_s": latencies, "assets": assets, "failures": failures, "cached": cached,
            "manifest": manifest}


def merge_sentences(
    entries: list[dict], manifest: dict, model: str, media_prefix: str = "words_media"
) -> list[dict]:
    """sentences.json plus the link to each image: image_path is media_prefix/<file>."""
    merged = []
    for entry in entries:
        rec = manifest.get(entry["id"])
        row = dict(entry)
        if rec and rec.get("status") == "ok":
            row.update(
                image_path=f"{media_prefix}/{rec['file']}",
                image_prompt=rec["image_prompt"],
                image_status="generated",
                image_model=rec.get("model", model),
                image_seed=rec.get("seed"),
                image_sha256=rec.get("sha256"),
            )
        else:
            row.update(
                image_path=None,
                image_prompt=rec["image_prompt"] if rec else None,
                image_status="failed" if rec else "pending",
                image_model=None, image_seed=None, image_sha256=None,
            )
        merged.append(row)
    return merged


# ---------------------------------------------------------------------------
# Performance and cost
# ---------------------------------------------------------------------------


def step_stats(latency_s: dict[str, float], load_s: float | None = None) -> dict:
    """One step of the run, in the shape of the example runs: per-asset times, median, total."""
    values = list(latency_s.values())
    if not values:
        return {"load_s": load_s, "latency_s": {}, "median_s": None, "total_s": 0.0}
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {
        "load_s": load_s,
        "latency_s": latency_s,
        "median_s": round(statistics.median(values), 4),
        "mean_s": round(statistics.fmean(values), 4),
        "p95_s": p95,
        "min_s": ordered[0],
        "max_s": ordered[-1],
        "total_s": round(sum(values) + (load_s or 0.0), 3),
    }


def price_for(gpu: str, billing: str, override: float | None) -> tuple[float | None, str]:
    if override is not None:
        return override, "--price-per-hour"
    row = PRICES.get(gpu)
    if not row:
        return None, f"no price for {gpu!r}: pass --price-per-hour"
    return row[billing], f"table, {gpu} {billing}, read {row['read']}"


def cost_report(
    latency_s: dict[str, float],
    *,
    startup_s: float,
    ready_wait_s: float,
    price_per_hour: float,
    price_source: str,
    n_total: int,
    api_price: float | None = None,
) -> dict:
    """The cost of this run and its projection, with the same arithmetic as lesson 05."""
    values = list(latency_s.values())
    counts = sorted({*COST_COUNTS, n_total})
    calc = common.calculate_cost(
        startup_s, ready_wait_s, values, price_per_hour, counts=counts, api_price=api_price
    )
    rate = price_per_hour / 3600.0
    run_usd = rate * (startup_s + ready_wait_s + sum(values))
    report = {
        "price_per_hour_usd": price_per_hour,
        "price_source": price_source,
        "rate_usd_per_s": rate,
        "t_gen_median_s": round(statistics.median(values), 4),
        "startup_s": startup_s,
        "ready_wait_s": ready_wait_s,
        "marginal_compute_usd": calc["marginal_compute_usd"],
        "fixed_run_usd": calc["fixed_run_usd"],
        "run_compute_usd": run_usd,
        "run_usd_per_generated_asset": run_usd / len(values),
        "projected_compute_usd_per_asset": calc["projected_compute_usd_per_asset"],
        "api_price_usd_per_asset": api_price,
        "breakeven_assets": calc["breakeven_assets"],
        "notes": [
            "Compute only: the Endpoint's GPU while it runs. Billing -> Usage has what you paid.",
            "Left out: bucket storage, egress, failed runs, first-image warm-up, idle time "
            "between requests, engineering time.",
            "startup_s is what you passed with --startup-s (Create to RUNNING, from the console); "
            "0 means it was not measured and the fixed cost is too low.",
            "N in projected_compute_usd_per_asset is images per run: F / N + c.",
        ],
    }
    return report


def build_metrics(
    run_id: str, entries: list[dict], result: dict, *, args, model: str, settings: dict,
    started_at: datetime, finished_at: datetime, ready_wait_s: float, status: str,
) -> dict:
    latency_s = result["latency_s"]
    price, source = price_for(args.gpu, args.billing, args.price_per_hour)
    cost = None
    if latency_s and price is not None:
        cost = cost_report(
            latency_s, startup_s=args.startup_s or 0.0, ready_wait_s=ready_wait_s,
            price_per_hour=price, price_source=source, n_total=len(entries),
            api_price=args.api_price,
        )
    return {
        "schema_version": 1,
        "kind": "image_pipeline",
        "run_id": run_id,
        "n": len(latency_s),
        "n_selected": len(entries),
        "n_cached": len(result["cached"]),
        "n_failed": len(result["failures"]),
        "sentences": str(Path(args.sentences).name),
        "model": model,
        "settings": settings,
        "gpu": args.gpu,
        "region": args.region,
        "billing": args.billing,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "runtime_s": round((finished_at - started_at).total_seconds(), 3),
        "startup_s": args.startup_s,
        "ready_wait_s": ready_wait_s,
        "steps": {"illustration": step_stats(latency_s)},
        "cost": cost,
        "assets": result["assets"],
        "failures": result["failures"],
        "status": status,
        "_note": "GPU, region and billing are what you passed: the client can't see the Endpoint's GPU.",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sentences", default=str(DEFAULT_SENTENCES))
    p.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="optional {id: prompt} overrides")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="folder for sentences_with_images.json and runs/")
    p.add_argument("--media-dir", help=f"folder for the images (default: {ENV_MEDIA_DIR} in .env, else assets/output/words_media)")
    p.add_argument("--env-file", default=None, help="BASE_URL and TOKEN (default: ./.env, else Module 1 code/.env)")
    p.add_argument("--ids", nargs="*", help="only these sentence ids")
    p.add_argument("--limit", type=int, help="only the first N sentences")
    p.add_argument("--force", action="store_true", help="regenerate even if unchanged")
    p.add_argument("--dry-run", action="store_true", help="print the plan and prompts; no network")
    p.add_argument("--retries", type=int, default=2, help="retries per image for busy/unreachable")
    # Generation settings
    p.add_argument("--size", default="1024x1024", help="WIDTHxHEIGHT, multiples of 32")
    p.add_argument("--seed", type=int, default=SANA.seed)
    p.add_argument("--steps", type=int, default=SANA.num_inference_steps)
    p.add_argument("--guidance", type=float, default=SANA.guidance_scale)
    # What the run cost: the client can't see these, so you tell it
    p.add_argument("--gpu", default="L40S", help="the GPU in your Endpoint form")
    p.add_argument("--billing", choices=["preemptible", "regular"], default="preemptible")
    p.add_argument("--region", default="eu-north1")
    p.add_argument("--price-per-hour", type=float, help="USD per GPU hour; overrides the table")
    p.add_argument("--startup-s", type=float, help="seconds from Create to RUNNING (console)")
    p.add_argument("--api-price", type=float, help="USD per image of a per-call API, for breakeven")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    media_dir = media_dir_from(args.media_dir, args.env_file)
    entries = select_entries(load_json(Path(args.sentences)), args.ids, args.limit)
    overrides = load_json(Path(args.prompts), default={})
    settings = {
        "seed": args.seed, "size": args.size, "num_inference_steps": args.steps,
        "guidance_scale": args.guidance, "negative_prompt": NEGATIVE_PROMPT,
    }
    model = SANA.model

    manifest = load_json(media_dir / "manifest.json", default={})
    todo = [
        e for e in entries
        if args.force
        or not is_done(
            manifest.get(e["id"]),
            request_key(model, build_prompt(e, overrides), settings),
            media_dir,
        )
    ]
    print(f"{len(entries)} sentences selected, {len(entries) - len(todo)} already done, "
          f"{len(todo)} to generate ({model}, {args.size}, seed {args.seed})")
    print(f"images go to {media_dir}")

    if args.dry_run:
        for e in todo[:5]:
            print(f"\n{e['id']}: {e['sentence_tr']}\n  -> {build_prompt(e, overrides)}")
        price, source = price_for(args.gpu, args.billing, args.price_per_hour)
        print(f"\nprice: {price} USD/h ({source})")
        return 0
    if not todo:
        print("Nothing to generate. Rewriting sentences_with_images.json.")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    started_at = datetime.now(UTC)
    ready_wait_s = 0.0
    result = {"latency_s": {}, "assets": [], "failures": [], "cached": [], "manifest": manifest}
    status = "failed"
    gen = None
    if todo:
        base, token = common.setup_endpoint(args.env_file or default_env_file())
        gen = ImageGenerator(base, token, model)
        t0 = time.perf_counter()
        common.wait_ready(base, token)
        ready_wait_s = round(time.perf_counter() - t0, 3)
        print(f"Endpoint ready after {ready_wait_s:.1f} s")
    try:
        result = run_pipeline(
            entries, gen, media_dir, model=model, settings=settings, overrides=overrides,
            force=args.force, retries=args.retries,
        )
        status = "completed" if not result["failures"] else "completed_with_failures"
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrupted: finished images are saved; run again to resume.")
    finally:
        finished_at = datetime.now(UTC)
        manifest = load_json(media_dir / "manifest.json", default={})
        write_json_atomic(
            out / "sentences_with_images.json",
            merge_sentences(load_json(Path(args.sentences)), manifest, model, media_prefix(media_dir, out)),
        )
        if result["latency_s"] or todo:
            metrics = build_metrics(
                run_id, entries, result, args=args, model=model, settings=settings,
                started_at=started_at, finished_at=finished_at,
                ready_wait_s=ready_wait_s, status=status,
            )
            write_json_atomic(out / "runs" / run_id / "metrics.json", metrics)
            print(f"Run record: {out / 'runs' / run_id / 'metrics.json'}")
            if metrics["cost"]:
                c = metrics["cost"]
                print(f"median {c['t_gen_median_s']} s/image | "
                      f"c = ${c['marginal_compute_usd']:.5f} | F = ${c['fixed_run_usd']:.4f} | "
                      f"N=1000: ${c['projected_compute_usd_per_asset']['1000']:.5f} per image")
    print("Stop or delete the Endpoint now: it bills while RUNNING.")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
