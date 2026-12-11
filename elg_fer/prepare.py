import argparse
import csv
import os
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

from .model import CLASSES

FER_SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
RAF_LABELS = dict(enumerate(
    ("surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"), start=1
))
CK_LABELS = {
    1: "anger", 3: "disgust", 4: "fear", 5: "happiness", 6: "sadness", 7: "surprise",
}


def fer2013(args):
    image_dir = args.output.parent / f"{args.output.stem}_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    with args.source.open(newline="", encoding="utf-8-sig") as source:
        for index, row in enumerate(csv.DictReader(source)):
            pixels = bytes(map(int, row["pixels"].split()))
            label = int(row["emotion"])
            if len(pixels) != 48 * 48 or not 0 <= label < len(CLASSES):
                raise ValueError(f"Invalid FER2013 image or label on CSV line {index + 2}")
            path = image_dir / f"{index:05d}.png"
            Image.frombytes("L", (48, 48), pixels).save(path)
            yield path, CLASSES[label], FER_SPLITS[row["Usage"]]


def rafdb(args):
    official_train, official_test = [], []
    for line in args.labels.read_text().splitlines():
        if not line.strip():
            continue
        name, label = line.split()
        stem = Path(name).stem
        image = args.images / f"{stem}_aligned.jpg"
        item = (image, RAF_LABELS[int(label)])
        if stem.startswith("train_"):
            official_train.append(item)
        elif stem.startswith("test_"):
            official_test.append(item)
        else:
            raise ValueError(f"Unknown RAF-DB partition for {name}")
    if not official_train or not official_test:
        raise ValueError("RAF-DB requires both official train and test rows")
    training, validation = train_test_split(
        official_train, test_size=0.1, random_state=args.seed,
        stratify=[label for _, label in official_train],
    )
    for split, items in (("train", training), ("val", validation), ("test", official_test)):
        for path, label in items:
            yield path, label, split


def ckplus(args):
    sequences = []
    for annotation in sorted(args.labels.glob("*/*/*_emotion.txt")):
        label = int(float(annotation.read_text().strip()))
        if label == 2:
            continue
        sequence = annotation.parent.relative_to(args.labels)
        frames = sorted((args.images / sequence).glob("*.png"))
        peak = args.images / sequence / annotation.name.replace("_emotion.txt", ".png")
        if len(frames) < 2 or not peak.is_file() or peak == frames[0]:
            raise ValueError(f"Missing distinct onset/peak frames for {annotation}")
        sequences.append((sequence.parts[0], frames[0], peak, CK_LABELS[label]))
    subjects = sorted({subject for subject, *_ in sequences})
    training, held_out = train_test_split(subjects, test_size=0.3, random_state=args.seed)
    validation, test = train_test_split(held_out, test_size=0.5, random_state=args.seed)
    splits = {subject: split for split, group in
              (("train", training), ("val", validation), ("test", test)) for subject in group}
    for subject, onset, peak, label in sequences:
        yield onset, "neutral", splits[subject]
        yield peak, label, splits[subject]


def main():
    parser = argparse.ArgumentParser(description="Prepare aligned face datasets for ELG-FER")
    subcommands = parser.add_subparsers(dest="dataset", required=True)
    fer = subcommands.add_parser("fer2013")
    fer.add_argument("source", type=Path)
    fer.set_defaults(convert=fer2013)
    raf = subcommands.add_parser("rafdb")
    raf.set_defaults(convert=rafdb)
    ck = subcommands.add_parser("ckplus")
    ck.set_defaults(convert=ckplus)
    for command in (raf, ck):
        command.add_argument("labels", type=Path)
        command.add_argument("images", type=Path)
        command.add_argument("--seed", type=int, default=42)
    for command in (fer, raf, ck):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(args.convert(args))
    if not rows:
        parser.error("No dataset rows found")
    for path, _, _ in rows:
        if not path.is_file():
            parser.error(f"Missing image: {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("path", "label", "split"))
        writer.writerows((os.path.relpath(path, args.output.parent), label, split)
                         for path, label, split in rows)
    print(f"Wrote {len(rows)} images to {args.output}")


if __name__ == "__main__":
    main()
