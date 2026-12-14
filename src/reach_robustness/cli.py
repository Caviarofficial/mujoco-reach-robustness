"""Run a frozen matrix, summarize its logs, and replay selected episodes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .analysis import calculate
from .experiment import PRESETS, Settings, dependency_versions, make_env, make_manifest, rollout


def json_line(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"


def save(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def export_summary(directory, manifest, episodes):
    from .plotting import make_figure

    summary = calculate(manifest, episodes)
    summary["source_sha256"] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "episodes.jsonl")
    }
    save(directory / "summary.json", summary)
    make_figure(summary, directory / "comparison.png")
    return summary


def execute(directory, preset, settings):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("choose an empty output directory to preserve existing runs")
    (directory / "logs").mkdir()

    with make_env(settings) as environment:
        manifest = make_manifest(environment, preset, settings)
        save(directory / "manifest.json", manifest)
        episodes = []
        with (directory / "episodes.jsonl").open("x", encoding="utf-8") as handle:
            for plan in manifest["runs"]:
                run_id = plan["run_id"]
                relative = f"logs/{run_id}.jsonl"
                steps = 0
                with (directory / relative).open("x", encoding="utf-8") as trace:
                    def on_step(row):
                        nonlocal steps
                        steps = row["step"]
                        trace.write(json_line(row))
                    try:
                        result = rollout(environment, plan, settings, on_step)
                    except Exception as exc:
                        result = {
                            "status": "error", "success": None, "steps": steps,
                            "failure_reason": f"{type(exc).__name__}: {exc}",
                        }
                        trace.write(json_line({"event": "error", "message": result["failure_reason"]}))
                entry = {
                    "run_id": run_id, "attempt_id": "1", "log_path": relative, **result,
                }
                episodes.append(entry)
                handle.write(json_line(entry))
                handle.flush()
    return export_summary(directory, manifest, episodes)


def pick_rerun(directory, outcome, run_id=None):
    manifest = read(directory / "manifest.json")
    planned = {row["run_id"]: row for row in manifest["runs"]}
    expected = outcome == "success"
    matches = [
        (planned[row["run_id"]], row)
        for row in read_lines(directory / "episodes.jsonl")
        if row["status"] == "completed" and row["success"] is expected and
        (run_id is None or row["run_id"] == run_id)
    ]
    if not matches:
        raise ValueError(f"no completed {outcome} episode matches this selection")
    return manifest, min(matches, key=lambda item: (item[0]["seed"], item[0]["order"]))


def record_video(directory, output, outcome, run_id):
    import imageio_ffmpeg

    manifest, (plan, original) = pick_rerun(directory, outcome, run_id)
    if manifest["versions"] != dependency_versions():
        raise ValueError("replay requires the recorded runtime versions")
    settings = Settings(**manifest["settings"])
    trace = read_lines(directory / original["log_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("choose a new .mp4 destination")
    temporary = output.with_name(f".{output.stem}.partial.mp4")
    if temporary.exists():
        raise ValueError("choose a destination without an existing partial video")
    writer = None
    observed = []

    def frame(image):
        nonlocal writer
        if writer is None:
            height, width = image.shape[:2]
            writer = imageio_ffmpeg.write_frames(str(temporary), (width, height), fps=round(1 / manifest["control_dt_s"]), codec="libx264")
            writer.send(None)
        writer.send(np.ascontiguousarray(image, dtype=np.uint8))

    try:
        with make_env(settings, render_mode="rgb_array") as env:
            replay = rollout(env, plan, settings, observed.append, frame)
        writer.close()
        for expected_step, actual_step in zip(trace, observed, strict=True):
            for field in ("goal_m", "next_position_m", "proposed_action", "executed_action"):
                np.testing.assert_allclose(actual_step[field], expected_step[field], rtol=0, atol=1e-8)
        if replay["success"] != original["success"] or replay["first_hit_step"] != original["first_hit_step"]:
            raise ValueError("replay outcome differs from the original")
        temporary.rename(output)
    except BaseException:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
        raise
    save(output.with_suffix(".json"), {
        "run_id": plan["run_id"], "condition": plan["condition_id"], "seed": plan["seed"],
        "preset": manifest["preset"], "result": replay, "verified_against": original["log_path"],
        "frame_count": len(observed) + 1, "fps": round(1 / manifest["control_dt_s"]),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(prog="reach-robustness")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--preset", choices=PRESETS, required=True)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--gain", type=float, default=8.0)
    run.add_argument("--noise-std", type=float, default=0.02)
    run.add_argument("--delay-steps", type=int)
    replay = commands.add_parser("replay")
    replay.add_argument("--run-dir", required=True, type=Path)
    replay.add_argument("--out", required=True, type=Path)
    replay.add_argument("--outcome", required=True, choices=("success", "failure"))
    replay.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            delay = args.delay_steps if args.delay_steps is not None else (25 if args.preset == "stress" else 2)
            result = execute(args.out, args.preset, Settings(gain=args.gain, noise_std=args.noise_std, delay_steps=delay))
            print(args.out / "summary.json")
            return int(any(row["execution_errors"] for row in result["conditions"].values()))
        record_video(args.run_dir, args.out, args.outcome, args.run_id)
        print(args.out)
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, AssertionError) as exc:
        print(f"reach-robustness: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
