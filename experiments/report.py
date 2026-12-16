import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, cohen_kappa_score, matthews_corrcoef

d = Path("reports/epoch4")
sources = ["FER", "RAF", "CK"]
results = {}
rows = []
report = [
    "# ELG-FER · Epoch 4",
    "",
    "FER = FER2013, RAF = RAF-DB Basic (Kaggle), CK = CK+48 (Kaggle). All scores below use test partitions. CK has no neutral targets. Macro metrics average supported classes. Pooled metrics combine predictions across images. Transfer pools only the two other datasets for each single-source run.",
    "",
    "The full model started from the class-balanced FER and CK checkpoint and trained on RAF for four epochs. Each single-source run started from ImageNet initialization and trained for four epochs. The fourth epoch was evaluated regardless of the validation ranking.",
    "",
    "|Training | Test | Images | Correct | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
details = []
transfer = []


def summarize(source, target, m):
    truth, pred = np.repeat(np.indices(m.shape).reshape(2, -1), m.ravel(), axis=1)
    present = np.flatnonzero(m.sum(1))
    cr = classification_report(
        truth,
        pred,
        labels=present,
        target_names=[labels[i] for i in present],
        output_dict=True,
        zero_division=0,
    )
    acc = float(m.trace() / m.sum())
    r = {
        "training": source,
        "test": target,
        "samples": int(m.sum()),
        "correct": int(m.trace()),
        "accuracy": acc,
    }
    for a in ["macro", "weighted"]:
        for k in ["precision", "recall", "f1-score"]:
            r[a + " " + k] = cr[a + " avg"][k]
    r.update(
        kappa=float(cohen_kappa_score(truth, pred)),
        MCC=float(matthews_corrcoef(truth, pred)),
    )
    rows.append(r)
    results[source + " / " + target] = dict(
        **r,
        classification_report=cr,
        confusion_matrix_order=labels,
        confusion_matrix=m.tolist(),
    )
    report.append(
        f"|{source}|{target}|{m.sum()}|{m.trace()}|"
        + "|".join(
            f"{x:.2%}"
            for x in [
                acc,
                r["macro precision"],
                r["macro recall"],
                r["macro f1-score"],
                r["weighted f1-score"],
            ]
        )
        + "|"
    )
    details.extend(
        [
            "",
            f"## {source} → {target}",
            "",
            "|Expression|Precision|Recall|F1|Support|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for i in present:
        v = cr[labels[i]]
        details.append(
            "|{}|{:.2%}|{:.2%}|{:.2%}|{}|".format(
                labels[i], v["precision"], v["recall"], v["f1-score"], int(v["support"])
            )
        )
    details.extend(
        [
            "",
            "Confusion matrix with actual classes in rows and predictions in columns.",
            "",
            "|Actual|" + "|".join(labels) + "|",
            "|---|" + "---:|" * 7,
        ]
        + [
            "|" + label + "|" + "|".join(map(str, row)) + "|"
            for label, row in zip(labels, m)
        ]
    )


for s in ["full", *sources]:
    file = d / (s + ".json")
    if not file.stat().st_size:
        raise ValueError(file)
    data = json.loads(file.read_text())
    history = [
        json.loads(line)
        for line in (Path("runs/epoch4") / (s + ".jsonl")).read_text().splitlines()
        if "validation_accuracy" in line
    ]
    assert [x["epoch"] for x in history] == [1, 2, 3, 4]
    (d / (s + ".history.json")).write_text(json.dumps(history, indent=2) + "\n")
    matrices = {}
    for t, item in zip(sources, data["datasets"]):
        labels = item["confusion_matrix_order"]
        m = np.array(item["confusion_matrix"])
        assert (
            item["split"] == "test"
            and m.sum() == item["samples"]
            and np.isclose(m.trace() / m.sum(), item["accuracy"])
        )
        summarize(s, t, m)
        matrices[t] = m
    summarize(s, "Pooled", sum(matrices.values()))
    if s in sources:
        other = sum(v for k, v in matrices.items() if k != s)
        summarize(s, "Transfer", other)
        transfer.append(other)
if len(transfer) == 3:
    summarize("All six directions", "Transfer", sum(transfer))
if rows:
    with (d / "metrics.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    (d / "metrics.json").write_text(json.dumps(results, indent=2))
    (d / "report.md").write_text("\n".join(report + details) + "\n")
    print("\n".join(report[6:]))
