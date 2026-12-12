"""Plot saved FER evaluations without loading checkpoints or running inference."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np


def bars(ax, labels, series, title, percent=False):
    y = np.arange(len(labels))
    width = 0.75 / len(series)
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        rects = ax.barh(y + offset, values, width, label=name)
        ax.bar_label(rects, fmt="%.1f%%" if percent else "%.1f", padding=4, fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1, max(map(max, series.values()))) * 1.22)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", alpha=.2)
    if len(series) > 1:
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=len(series),
                  fontsize=8, frameon=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    folder = "runs" if (root / "runs/fer2013-pilot/full.json").exists() else "reports"
    parser.add_argument("run", nargs="?", type=Path,
                        default=root / folder / "fer2013-pilot")
    parser.add_argument("--show", action="store_true", help="Also open interactive figures")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.axisbelow": True, "axes.titleweight": "bold",
                         "axes.prop_cycle": plt.cycler(color=[
                             "#14659a", "#e47a32", "#148577", "#87579c", "#bd425d",
                             "#757625", "#57607f", "#a36543", "#369dc4"])})
    output = args.run / "plots"

    def save(fig, name):
        output.mkdir(exist_ok=True)
        path = output / (name + ".png")
        fig.savefig(path, dpi=150)
        print(path)
        if not args.show:
            plt.close(fig)

    groups = {}
    benchmarks = {}
    for path in sorted(args.run.glob("*.json")):
        report = json.loads(path.read_text())
        if not isinstance(report, dict):
            continue
        if "variants" in report and "cpu_threads" in report:
            benchmarks[path.stem] = report
        for data in report.get("datasets", []):
            if "classification_report" in data:
                key = data["manifest"], data["split"], data["samples"]
                groups.setdefault(key, {})[path.stem] = (data, report)

    logs = sorted(args.run.glob("*.train.jsonl"))
    if (args.run / "train.jsonl").exists():
        logs.append(args.run / "train.jsonl")
    if not (logs or groups or benchmarks):
        parser.error(f"No FER metrics found in {args.run}")

    if logs:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        fig.suptitle(f"{args.run.name}  /  Training", fontsize=16)
        for path in logs:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            for ax, metric, scale, title in zip(axes, ["train_loss", "validation_accuracy"],
                                                [1, 100], ["Training loss", "Validation accuracy (%)"]):
                points = [(r["epoch"], scale*r[metric]) for r in rows if metric in r]
                if metric == "train_loss":
                    points.extend((r["epoch"] - 1 + r["batch"]/r["batches"],
                                   r["train_loss_so_far"]) for r in rows
                                  if "train_loss_so_far" in r)
                if not points:
                    continue
                ax.plot(*zip(*sorted(points)),
                        marker="o", label=path.name.split(".")[0])
                ax.set(xlabel="Epoch", title=title)
                if len(points) == 1:
                    ax.set_xticks([points[0][0]])
                elif metric != "train_loss" or not any("batch" in r for r in rows):
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.grid(alpha=.2)
        axes[1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
        save(fig, "training")

    for name, report in benchmarks.items():
        variants = report["variants"]
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        bars(ax, list(variants), {p.upper(): [v[p+"_ms"] for v in variants.values()]
                                  for p in ("p50", "p95")},
             f"CPU latency (ms)  /  Threads = {report['cpu_threads']}")
        save(fig, name)

    for index, ((manifest, split, count), records) in enumerate(groups.items(), 1):
        names = sorted(records, key=lambda n: records[n][0]["accuracy"], reverse=True)
        caption = f"{Path(manifest).name}  /  {split}  /  {count:,} samples"
        fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.5, 1, 1]})
        fig.suptitle(caption, fontsize=16)
        datasets, reports = zip(*(records[n] for n in names))
        bars(axes[0], names, {
            "Accuracy": [100*d["accuracy"] for d in datasets],
            "Macro F1": [100*d["classification_report"]["macro avg"]["f1-score"]
                         for d in datasets]}, "Scores (%)", True)
        for ax, key, title in zip(axes[1:], ["parameters", "estimated_flops"],
                                  ["Parameters (millions)", "Estimated FLOPs (millions)"]):
            bars(ax, names, {title: [r[key]/1e6 for r in reports]}, title)
        save(fig, f"comparison-{index}")

        for name, data in zip(names, datasets):
            labels = data["confusion_matrix_order"]
            matrix = np.array(data["confusion_matrix"])
            fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
            fig.suptitle(f"{name}  /  {caption}  /  Accuracy {data['accuracy']:.1%}", fontsize=15)
            bars(left, labels, {metric.capitalize(): [
                100*data["classification_report"][label][metric] for label in labels]
                for metric in ("precision", "recall", "f1-score")}, "Class scores (%)", True)
            right.imshow(matrix, cmap="Blues", vmin=0)
            right.set(xticks=range(len(labels)), yticks=range(len(labels)),
                      yticklabels=labels, xlabel="Predicted", ylabel="Actual",
                      title="Confusion matrix · sample counts")
            right.set_xticklabels(labels, rotation=35, ha="right")
            threshold = matrix.max() * .55
            for (i, j), value in np.ndenumerate(matrix):
                right.text(j, i, str(value), ha="center", va="center",
                           color="white" if value > threshold else "#10283e")
            save(fig, f"{name}-{index}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
