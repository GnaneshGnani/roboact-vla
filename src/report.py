import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import project_path
from src.config import write_json


def parse_args():
    parser = argparse.ArgumentParser(description = "Build RoboAct-VLA report from runs and evals.")
    parser.add_argument("--run-dir", action = "append", default = [])
    parser.add_argument("--eval-report", action = "append", default = [])
    parser.add_argument("--output-path", type = str, default = "reports/roboact_vla_report.md")
    return parser.parse_args()


def read_json(path):
    path = project_path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding = "utf-8"))


def read_metrics(run_dir):
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return []
    records = []
    for line in metrics_path.read_text(encoding = "utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def plot_run(run_dir, records):
    if not records:
        return None
    plot_path = run_dir / "loss_curve.png"
    steps = [record["step"] for record in records]
    train_loss = [record["train_loss"] for record in records]
    val_steps = [record["step"] for record in records if "val_loss" in record]
    val_loss = [record["val_loss"] for record in records if "val_loss" in record]
    plt.figure(figsize = (8, 4))
    plt.plot(steps, train_loss, label = "train")
    if val_steps:
        plt.plot(val_steps, val_loss, marker = "o", label = "val")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title(run_dir.name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi = 160)
    plt.close()
    return plot_path


def eval_row(report, path):
    if report is None:
        return None
    return {
        "name": report.get("name") or Path(path).stem,
        "split": report.get("split"),
        "samples": report.get("samples"),
        "loss": report.get("loss"),
        "action_l1": report.get("action_l1"),
        "continuous_l1": report.get("continuous_l1"),
        "continuous_mse": report.get("continuous_mse"),
        "gripper_accuracy": report.get("gripper_accuracy"),
        "chunk_l1": report.get("chunk_l1"),
        "sampling_steps": report.get("sampling_steps"),
    }


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "%.5f" % value
    return str(value)


def find_eval_row(rows, name):
    for row in rows:
        if row.get("name") == name:
            return row
    return None


def main():
    args = parse_args()
    if not args.run_dir:
        args.run_dir = ["artifacts/runs/droid100_open_loop"]
    if not args.eval_report:
        args.eval_report = ["reports/droid100_test_eval.json"]
    output_path = project_path(args.output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    run_summaries = []
    plot_paths = []
    for run_dir_raw in args.run_dir:
        run_dir = project_path(run_dir_raw)
        records = read_metrics(run_dir)
        plot_path = plot_run(run_dir, records)
        if plot_path is not None:
            plot_paths.append(plot_path)
        summary = read_json(run_dir / "run_summary.json") or {}
        summary["run_dir"] = str(run_dir)
        summary["num_metric_records"] = len(records)
        run_summaries.append(summary)

    eval_reports = [(path, read_json(path)) for path in args.eval_report]
    eval_rows = [eval_row(report, path) for path, report in eval_reports if report is not None]
    write_json(output_path.with_suffix(".json"), {
        "runs": run_summaries,
        "evals": eval_rows,
        "plots": [str(path) for path in plot_paths],
    })

    lines = [
        "# RoboAct-VLA Report",
        "",
        "## Scope",
        "",
        "RoboAct-VLA trains open-loop video-language-action policies on DROID 100. The visual encoder is frozen CLIP, frame features are cached once, and the trainable policies learn temporal fusion over camera-frame tokens, task text features, and robot state.",
        "",
        "The project includes deterministic behavior cloning and an action-chunk diffusion policy phase. This is evidence for video-temporal robot policy training and VLA-style action prediction. It is not a claim of closed-loop robot deployment.",
        "",
        "## Runs",
        "",
        "| run | steps | best val loss | final train loss | params | world size |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in run_summaries:
        final_record = summary.get("final_record") or {}
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            Path(summary.get("run_dir", "")).name,
            format_value(summary.get("steps_completed")),
            format_value(summary.get("best_val_loss")),
            format_value(final_record.get("train_loss")),
            format_value(summary.get("model_parameters")),
            format_value(summary.get("world_size")),
        ))

    lines.extend([
        "",
        "## Evaluation",
        "",
        "| eval | split | samples | loss | action L1 | chunk L1 | continuous L1 | continuous MSE | gripper acc | sampling steps |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in eval_rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            format_value(row.get("name")),
            format_value(row.get("split")),
            format_value(row.get("samples")),
            format_value(row.get("loss")),
            format_value(row.get("action_l1")),
            format_value(row.get("chunk_l1")),
            format_value(row.get("continuous_l1")),
            format_value(row.get("continuous_mse")),
            format_value(row.get("gripper_accuracy")),
            format_value(row.get("sampling_steps")),
        ))

    if plot_paths:
        lines.extend(["", "## Plots", ""])
        for plot_path in plot_paths:
            relative = plot_path.relative_to(output_path.parent.parent) if output_path.parent.parent in plot_path.parents else plot_path
            lines.append("- `%s`" % relative)

    lines.extend([
        "",
        "## Useful Ablations",
        "",
        "- Full: video + state + task text.",
        "- No text: video + state only, tests whether task conditioning matters.",
        "- No video: state + task text only, tests whether visual context is actually used.",
        "- Single frame: state + text + one frame, tests temporal window value.",
        "- Masked evals: evaluate the full checkpoint with state/video/text features zeroed at test time to measure reliance on each input.",
        "- No-state and video-only runs: train policies with robot state removed, so visual features cannot be bypassed by proprioceptive state.",
        "- Diffusion policy: train a denoising model over future action chunks instead of a deterministic one-step action head.",
        "- Diffusion horizon and sampling-step ablations: test multimodal action modeling, latency, and action-chunk prediction quality.",
        "",
        "## Interpretation",
        "",
        "The initial DROID 100 ablations show that robot state is a strong shortcut: the no-video policy can outperform the full policy. The correct interpretation is that the open-loop DROID 100 setup proves a real VLA pipeline, but the state-conditioned benchmark does not by itself prove that video is necessary. Masked and no-state diagnostics are included to make this claim boundary explicit.",
    ])
    full_row = find_eval_row(eval_rows, "droid100_test_eval")
    no_video_row = find_eval_row(eval_rows, "droid100_no_video_eval")
    mask_state_row = find_eval_row(eval_rows, "full_mask_state")
    no_state_row = find_eval_row(eval_rows, "no_state")
    video_only_row = find_eval_row(eval_rows, "video_only")
    if full_row and no_video_row:
        lines.append("")
        lines.append("Full action L1 is `%s`, while no-video action L1 is `%s`; lower is better, so robot state is sufficient for much of this open-loop benchmark." % (
            format_value(full_row.get("action_l1")),
            format_value(no_video_row.get("action_l1")),
        ))
    if mask_state_row:
        lines.append("")
        lines.append("Masking state in the full checkpoint raises action L1 to `%s`, confirming that the trained model relies heavily on proprioceptive state." % format_value(mask_state_row.get("action_l1")))
    if no_state_row and video_only_row:
        lines.append("")
        lines.append("When state is removed during training, video-only action L1 is `%s` and video+text no-state action L1 is `%s`. This is a weak positive visual signal, but it is not strong enough to claim video improves the original state-conditioned setup." % (
            format_value(video_only_row.get("action_l1")),
            format_value(no_state_row.get("action_l1")),
        ))

    lines.extend([
        "",
        "## Claim Boundary",
        "",
        "The project demonstrates open-loop VLA-style behavior cloning on real robot videos. A stronger next step would add closed-loop simulation evaluation in LIBERO or a LeRobot-compatible environment.",
    ])
    output_path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    print("wrote %s" % output_path)


if __name__ == "__main__":
    main()
