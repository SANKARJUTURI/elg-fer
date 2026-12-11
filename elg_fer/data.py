import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .model import CLASSES, SIZE

SPLITS = ("train", "val", "test")


def preprocess(training=False):
    steps = [transforms.Resize((SIZE, SIZE), antialias=True)]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
    return transforms.Compose([
        *steps, transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


class Faces(Dataset):
    def __init__(self, manifest, split, training=False):
        manifest = Path(manifest).resolve()
        with manifest.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not {"path", "label", "split"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest} requires path, label and split columns")
            rows = list(reader)
        for row in rows:
            if row["split"] not in SPLITS or row["label"] not in CLASSES or not row["path"]:
                raise ValueError(f"Invalid dataset row in {manifest}: {row}")
        self.samples = [(manifest.parent / row["path"], CLASSES.index(row["label"]))
                        for row in rows if row["split"] == split]
        if not self.samples:
            raise ValueError(f"{manifest} has no {split} images")
        self.targets = [label for _, label in self.samples]
        self.transform = preprocess(training)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
