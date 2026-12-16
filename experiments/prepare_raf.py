# https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset
import csv
import hashlib
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

from elg_fer.prepare import RAF_LABELS

root = Path("data/raf-kaggle")
seen = set()
rows = []
for split, n in [("test", 3068), ("train", 12271)]:
    with (root / f"{split}_labels.csv").open() as f:
        items = list(csv.DictReader(f))
    assert len(items) == n
    if split == "train":
        items, val = train_test_split(
            items, test_size=0.1, stratify=[r["label"] for r in items], random_state=42
        )
    for part, group in (
        [(split, items), ("val", val)] if split == "train" else [(split, items)]
    ):
        for r in group:
            p = Path("DATASET") / split / r["label"] / r["image"]
            with Image.open(root / p) as im:
                key = hashlib.sha256(im.convert("RGB").tobytes()).digest()
            if key in seen and part != "test":
                continue
            seen.add(key)
            rows.append((p, RAF_LABELS[int(r["label"])], part))
        print(part, sum(row[2] == part for row in rows))
with (root / "manifest.csv").open("w") as f:
    csv.writer(f).writerows([("path", "label", "split"), *rows])
