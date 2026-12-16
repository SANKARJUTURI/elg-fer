import csv
import re
from collections import Counter
from pathlib import Path
from random import Random

root = Path("data/ckplus-kaggle")
images = []
for image in sorted((root / "CK+48").glob("*/*.png")):
    if image.parent.name == "contempt":
        continue
    subject = re.fullmatch(r"(S\d+)_\d+_\d+", image.stem)[1]
    label = {"happy": "happiness"}.get(image.parent.name, image.parent.name)
    images.append((image.relative_to(root), label, subject))

subjects = sorted({subject for _, _, subject in images})
labels = {label for _, label, _ in images}
split_names = ("train", "val", "test")
train_end = round(len(subjects) * 0.70)
val_end = round(len(subjects) * 0.85)
random = Random(42)
for _ in range(1000):
    random.shuffle(subjects)
    groups = (subjects[:train_end], subjects[train_end:val_end], subjects[val_end:])
    splits = {
        subject: name for name, group in zip(split_names, groups) for subject in group
    }
    if all(
        {label for _, label, subject in images if splits[subject] == name} == labels
        for name in split_names
    ):
        break
else:
    raise ValueError(
        "Could not find subject-disjoint splits with all classes represented"
    )

with (root / "manifest.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("path", "label", "split"))
    writer.writerows((path, label, splits[subject]) for path, label, subject in images)

for name, group in zip(split_names, groups):
    counts = Counter(label for _, label, subject in images if splits[subject] == name)
    print(name, len(group), sum(counts.values()), dict(counts))
