"""Offline tests for image_pipeline.py: a fake generator stands in for the Endpoint (no network, no GPU)."""
import json
import urllib.error

import image_pipeline as ip

MODEL = "test/model"
SETTINGS = {
    "seed": 7, "size": "512x512", "num_inference_steps": 20,
    "guidance_scale": 4.5, "negative_prompt": ip.NEGATIVE_PROMPT,
}


def entry(sid="001-olmak-1", en="Tomorrow the weather at the beach will be very hot."):
    return {"id": sid, "verb": "olmak", "sentence_tr": "Yarın sahilde hava çok sıcak olacak.",
            "translation_en": en, "translation_ru": "Завтра жарко.", "status": "ok"}


class FakeGen:
    """Writes a few bytes per call and reports a scripted time. Can fail on chosen calls."""

    def __init__(self, times=(1.0,), fail=None):
        self.times, self.fail, self.calls = list(times), dict(fail or {}), []
        self.last_s = None

    def generate_image(self, prompt, *, out, **settings):
        n = len(self.calls)
        self.calls.append((prompt, settings))
        if n in self.fail:
            raise self.fail[n]
        out.write_bytes(b"\x89PNG\r\n\x1a\n" + prompt.encode())
        self.last_s = self.times[n % len(self.times)]
        return out


def http_error(code):
    err = urllib.error.HTTPError("u", code, "x", {}, None)
    exc = RuntimeError(f"HTTP {code} from /v1/images/generations")
    exc.__cause__ = err
    return exc


def run(entries, gen, out, **kw):
    return ip.run_pipeline(entries, gen, out, model=MODEL, settings=SETTINGS, log=lambda *_: None,
                           sleep=lambda _s: None, **kw)


def test_prompt_uses_translation_not_turkish_and_override_wins():
    e = entry()
    prompt = ip.build_prompt(e)
    assert "beach" in prompt and "sahilde" not in prompt and "no text" in prompt
    assert ip.build_prompt(e, {e["id"]: " my prompt "}) == "my prompt"


def test_generates_saves_and_writes_manifest(tmp_path):
    result = run([entry("a"), entry("b")], FakeGen(times=(2.0, 1.0)), tmp_path)
    assert result["latency_s"] == {"a": 2.0, "b": 1.0}
    assert (tmp_path / "a.png").is_file()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["a"]["status"] == "ok" and len(manifest["a"]["sha256"]) == 64
    assert [a["id"] for a in result["assets"]] == ["a", "b"]


def test_second_run_reuses_images_and_changed_prompt_regenerates(tmp_path):
    run([entry("a")], FakeGen(), tmp_path)
    gen = FakeGen()
    again = run([entry("a")], gen, tmp_path)
    assert again["cached"] == ["a"] and gen.calls == []
    changed = run([entry("a")], gen, tmp_path, overrides={"a": "a new prompt"})
    assert changed["cached"] == [] and len(gen.calls) == 1
    forced = run([entry("a")], gen, tmp_path, overrides={"a": "a new prompt"}, force=True)
    assert len(gen.calls) == 2 and forced["latency_s"]


def test_transient_error_is_retried_and_other_error_is_recorded(tmp_path):
    gen = FakeGen(fail={0: http_error(503)})
    result = run([entry("a")], gen, tmp_path)
    assert result["latency_s"] == {"a": 1.0} and len(gen.calls) == 2

    gen = FakeGen(fail={0: http_error(400)})
    result = run([entry("b"), entry("c")], gen, tmp_path)
    assert [f["id"] for f in result["failures"]] == ["b"]
    assert "c" in result["latency_s"]  # one failure does not stop the run
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["b"]["status"] == "failed"


def test_merge_links_images_and_marks_pending_and_failed(tmp_path):
    run([entry("a")], FakeGen(), tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["b"] = {"id": "b", "status": "failed", "image_prompt": "p", "file": "b.png"}
    merged = {r["id"]: r for r in ip.merge_sentences([entry("a"), entry("b"), entry("c")], manifest, MODEL)}
    assert merged["a"]["image_path"] == "words_media/a.png" and merged["a"]["image_status"] == "generated"
    assert merged["b"]["image_status"] == "failed" and merged["b"]["image_path"] is None
    assert merged["c"]["image_status"] == "pending"
    assert merged["a"]["sentence_tr"]  # original fields are kept


def test_step_stats_has_the_example_run_shape():
    s = ip.step_stats({"a": 1.0, "b": 3.0, "c": 2.0})
    assert s["median_s"] == 2.0 and s["total_s"] == 6.0 and s["load_s"] is None
    assert s["min_s"] == 1.0 and s["max_s"] == 3.0
    assert ip.step_stats({})["median_s"] is None


def test_cost_matches_lesson_05_arithmetic():
    rate = 3600.0  # 1 USD per second keeps the numbers readable
    report = ip.cost_report(
        {"a": 1.0, "b": 2.0, "c": 3.0}, startup_s=100.0, ready_wait_s=20.0,
        price_per_hour=rate, price_source="test", n_total=3, api_price=5.0,
    )
    assert report["marginal_compute_usd"] == 2.0  # median 2 s
    assert report["fixed_run_usd"] == 120.0
    assert report["run_compute_usd"] == 126.0 and report["run_usd_per_generated_asset"] == 42.0
    projected = report["projected_compute_usd_per_asset"]
    assert projected["1"] == 122.0 and projected["1000"] == 120.0 / 1000 + 2.0
    assert "3" in projected  # the run's own N
    assert report["breakeven_assets"] == 40  # ceil(120 / (5 - 2))


def test_price_table_and_override():
    assert ip.price_for("L40S", "preemptible", None)[0] == 0.75
    assert ip.price_for("L40S", "regular", None)[0] == 1.55
    assert ip.price_for("L40S", "regular", 9.0) == (9.0, "--price-per-hour")
    assert ip.price_for("B200", "regular", None)[0] is None


def test_select_entries_limit_and_ids():
    entries = [entry("a"), entry("b"), {**entry("c"), "status": "needs_review"}]
    assert [e["id"] for e in ip.select_entries(entries, None, None)] == ["a", "b"]
    assert [e["id"] for e in ip.select_entries(entries, None, 1)] == ["a"]
    assert [e["id"] for e in ip.select_entries(entries, ["b"], None)] == ["b"]


def test_main_writes_images_links_and_run_record(tmp_path, monkeypatch):
    sentences = tmp_path / "s.json"
    sentences.write_text(json.dumps([entry("a"), entry("b")]))
    out = tmp_path / "out"
    media = tmp_path / "elsewhere" / "pics"
    env = tmp_path / "test.env"
    env.write_text(f"{ip.ENV_MEDIA_DIR}={media}\n")
    gen = FakeGen(times=(1.0, 3.0))
    monkeypatch.setattr(ip.common, "setup_endpoint", lambda env_file=None: ("https://x", "t"))
    monkeypatch.setattr(ip.common, "wait_ready", lambda base, token: {"data": [1]})
    monkeypatch.setattr(ip, "ImageGenerator", lambda base, token, model: gen)

    code = ip.main(["--sentences", str(sentences), "--out", str(out), "--prompts",
                    str(tmp_path / "none.json"), "--gpu", "L40S", "--startup-s", "60",
                    "--env-file", str(env)])
    assert code == 0

    linked = json.loads((out / "sentences_with_images.json").read_text())
    assert [r["image_path"] for r in linked] == [(media / "a.png").as_posix(), (media / "b.png").as_posix()]
    assert (media / "a.png").is_file() and (media / "manifest.json").is_file()
    (run_dir,) = (out / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["status"] == "completed" and metrics["n"] == 2
    assert metrics["steps"]["illustration"]["median_s"] == 2.0
    cost = metrics["cost"]
    assert cost["price_per_hour_usd"] == 0.75 and cost["startup_s"] == 60.0
    assert cost["projected_compute_usd_per_asset"]["1000"] > cost["marginal_compute_usd"]
    assert "https://x" not in json.dumps(metrics)  # the record never holds the Endpoint URL or token


def test_media_dir_comes_from_cli_then_env_file_then_default(tmp_path, monkeypatch):
    monkeypatch.delenv(ip.ENV_MEDIA_DIR, raising=False)
    env = tmp_path / "a.env"
    env.write_text(f"{ip.ENV_MEDIA_DIR}=assets/output/words_media\nTOKEN=secret\n")
    assert ip.media_dir_from(None, env) == ip.HERE / "assets" / "output" / "words_media"
    assert ip.media_dir_from("/tmp/x", env) == ip.Path("/tmp/x")  # --media-dir wins
    env.write_text("TOKEN=secret\n")
    assert ip.media_dir_from(None, env) == ip.DEFAULT_MEDIA
    monkeypatch.setenv(ip.ENV_MEDIA_DIR, "from_environment")
    assert ip.media_dir_from(None, env) == ip.HERE / "from_environment"


def test_media_prefix_is_relative_inside_out_and_absolute_outside(tmp_path):
    assert ip.media_prefix(tmp_path / "out" / "words_media", tmp_path / "out") == "words_media"
    assert ip.media_prefix(tmp_path / "pics", tmp_path / "out") == (tmp_path / "pics").as_posix()


def test_dry_run_makes_no_files_and_no_network(tmp_path, capsys):
    sentences = tmp_path / "s.json"
    sentences.write_text(json.dumps([entry("a")]))
    out = tmp_path / "out"
    code = ip.main(["--sentences", str(sentences), "--out", str(out), "--dry-run"])
    assert code == 0 and not out.exists()
    assert "1 to generate" in capsys.readouterr().out
