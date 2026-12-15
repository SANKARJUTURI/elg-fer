"""Build the public metrics page from counts for all and displayed predictions."""
import json
from pathlib import Path

data = json.loads(Path("reports/current.json").read_text())
labels = [name.title() for name in data["classes"]]
page = [Path("web/metrics-header.html").read_text(), """<body><main>
<header><h1>ELG-FER · Model evaluation</h1>
<p>Version 1.1.0 · Class-balanced checkpoint · Held-out expression crops</p>
<nav><a href="./">Open app</a><a href="#fer">FER2013</a><a href="#ck">CK+48</a>
<a href="#training">Training</a><a href="reports/current.json">Raw counts</a></nav></header>"""]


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
page.extend(['<section><h2>Test results</h2>',
             table(["Dataset", "Correct", "Accuracy", "Macro F1", "Coverage", "Accuracy when labeled"], overview),
             f'<p>Accuracy includes every image. Coverage is the share receiving a label at the {p["threshold"]:.0%} threshold (temperature {p["temperature"]}). Filtered scores include only those labeled images.</p></section>',
             *details, '<section id="training"><h2>Fine-tuning · Combined validation set</h2>',
             table(["Epoch", "Training loss", "Validation accuracy"],
                   [[e["epoch"], round(e["train_loss"], 4), pct(e["validation_accuracy"])] for e in data["training"]]),
             '</section><p><a href="reports/FER2013_REPORT.md">Earlier FER2013 experiments and ablations</a></p></main></body></html>'])
Path("metrics.html").write_text("\n".join(page)+"\n")
