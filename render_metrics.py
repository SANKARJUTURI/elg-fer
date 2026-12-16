"""Build the public metrics page from counts for all and displayed predictions."""
import json
from pathlib import Path

data = json.loads(Path("reports/current.json").read_text())
labels = [name.title() for name in data["classes"]]
page = [Path("web/metrics-header.html").read_text(), """<body><main>
<header><h1>ELG-FER · Model evaluation</h1>
<p>Epoch 4 research results and deployed app benchmarks</p>
<nav><a href="./">Open app</a><a href="#epoch4">Epoch 4</a><a href="#transfer">Cross-dataset</a><a href="#app">Deployed app</a>
<a href="#training">App training</a><a href="reports/current.json">App counts</a></nav></header>"""]


def table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>' +
            ''.join(f'<th scope="col">{h}</th>' for h in headers) +
            '</tr></thead><tbody>\n' + '\n'.join(
                f'<tr><th scope="row">{first}</th>' +
                ''.join(f'<td>{v}</td>' for v in rest) + '</tr>'
                for first, *rest in rows) + '</tbody></table></div>')


def pct(a, b=1):
    return f"{a/b:.2%}" if b else "—"


def total(m):
    return sum(map(sum, m))


def correct(m):
    return sum(row[i] for i, row in enumerate(m))


def epoch_four():
    root = Path("reports/epoch4")
    metrics = json.loads((root / "metrics.json").read_text())
    names = {"FER": "FER2013", "RAF": "RAF-DB", "CK": "CK+48", "Pooled": "Combined"}
    sources = ["FER", "RAF", "CK"]
    overview = []
    details = []
    for key, name in names.items():
        result = metrics[f"full / {key}"]
        overview.append([name, f'{result["correct"]:,} / {result["samples"]:,}',
                         *[pct(result[k]) for k in ("accuracy", "macro precision", "macro recall",
                                                    "macro f1-score", "weighted f1-score")]])
        report = result["classification_report"]
        expressions = result["confusion_matrix_order"]
        rows = [[label.title(), int(report[label]["support"]),
                 *[pct(report[label][k]) for k in ("precision", "recall", "f1-score")]]
                for label in expressions if label in report]
        matrix = [[label.title(), *row] for label, row in
                  zip(expressions, result["confusion_matrix"])]
        details.extend([f'<details><summary>{name} · Class scores and confusion matrix</summary>',
                        table(["Expression", "Images", "Precision", "Recall", "F1"], rows),
                        table(["Actual ↓ / Predicted →", *expressions], matrix), '</details>'])
    transfer = [[names[s], *[pct(metrics[f"{s} / {t}"]["accuracy"]) for t in sources]]
                for s in sources]
    history = json.loads((root / "full.history.json").read_text())
    return [
        '<section id="epoch4"><h2>Epoch 4 · Research model</h2>',
        '<p>The full model started from the app checkpoint trained on FER2013 and CK+48, then fine-tuned on RAF-DB for four epochs. Scores include every test image before confidence filtering.</p>',
        table(["Test set", "Correct", "Accuracy", "Macro precision", "Macro recall",
               "Macro F1", "Weighted F1"], overview),
        '<p class="note">Combined scores pool all test images. CK+48 has six target classes and no neutral examples. Macro scores average classes with test examples.</p>',
        *details, '</section>',
        '<section id="transfer"><h2>Cross-dataset accuracy</h2>',
        '<p>Each row starts from ImageNet weights and trains on one expression dataset for four epochs. The diagonal measures performance on the training source’s test split. The other cells measure transfer.</p>',
        table(["Trained on ↓ / Tested on →", *[names[s] for s in sources]], transfer),
        '<p>RAF-DB and CK+48 use Kaggle variants. The CK+48 splits separate subjects. FER2013 uses PrivateTest.</p>',
        '<p><a href="reports/epoch4/metrics.csv">All scores (CSV)</a> · <a href="reports/epoch4/metrics.json">Counts and class metrics (JSON)</a> · <a href="reports/epoch4/report.md">Detailed report</a></p></section>',
        '<section><h2>RAF-DB fine-tuning · Full model</h2>',
        table(["Epoch", "Training loss", "Validation accuracy"],
              [[e["epoch"], round(e["train_loss"], 4), pct(e["validation_accuracy"])] for e in history]),
        '</section>']


page.extend(epoch_four())

overview = []
details = []
for name, (m, shown) in data["datasets"].items():
    n, covered = total(m), total(shown)
    rows, heat, f1s = [], [], []
    for i, row in enumerate(m):
        count = sum(row)
        predicted = sum(col[i] for col in m)
        if count:
            f1s.append(2*row[i]/(count+predicted))
        rows.append([labels[i], count, row[i], pct(row[i], count), pct(row[i], predicted),
                     pct(2*row[i], count+predicted) if count else "—",
                     pct(sum(shown[i]), count), pct(shown[i][i], sum(shown[i]))])
        heat.append([labels[i]] + [
            f'<span class="heat" style="background:rgba(35,170,145,{v/max(count,1)*.65:.3f})">{v}</span>'
            for v in row])
    overview.append([name, f"{correct(m):,} / {n:,}", pct(correct(m), n),
                     pct(sum(f1s), len(f1s)), pct(covered, n), pct(correct(shown), covered)])
    anchor = "fer" if name == "FER2013" else "ck"
    details.extend([f'<section id="{anchor}"><h2>{name} · Expressions</h2>',
                    table(["Expression", "Images", "Correct", "Recall", "Precision", "F1",
                           "Coverage", "Recall when labeled"], rows),
                    '<p class="note">Recall is the share of each expression identified correctly. A dash means no applicable samples.</p></section>',
                    f'<section><h2>{name} · Confusion matrix</h2><p>Rows show actual expressions. Columns show top predictions before confidence filtering. Darker cells represent a larger share of the row.</p>',
                    table(["Actual ↓"] + labels, heat), '</section>'])
p = data["policy"]
page.extend(['<section id="app"><h2>Deployed app · v1.1.0</h2><p>The browser uses the earlier class-balanced checkpoint. Its confidence filter applies only to the app results below.</p>',
             table(["Dataset", "Correct", "Accuracy", "Macro F1", "Coverage", "Accuracy when labeled"], overview),
             f'<p>Accuracy includes every image. Coverage is the share receiving a label at the {p["threshold"]:.0%} threshold (temperature {p["temperature"]}). Filtered scores include only those labeled images.</p></section>',
             *details, '<section id="training"><h2>Fine-tuning · Combined validation set</h2>',
             table(["Epoch", "Training loss", "Validation accuracy"],
                   [[e["epoch"], round(e["train_loss"], 4), pct(e["validation_accuracy"])] for e in data["training"]]),
             '</section><p><a href="reports/FER2013_REPORT.md">Earlier FER2013 experiments and ablations</a></p></main></body></html>'])
Path("metrics.html").write_text("\n".join(page)+"\n")
