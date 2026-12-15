"""Regenerate held-out counts for the deployed ELG-FER checkpoint."""
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from elg_fer.data import Faces
from elg_fer.model import CLASSES, load_model

root = Path("runs/class-balance")
torch.set_num_threads(4)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(root / "elg.pt", device)
policy = model.inference_policy
assert policy == json.loads(Path("web/elg-fer.policy.json").read_text())
results = {}
with torch.inference_mode():
    for name, path in [("FER2013", "data/fer.csv"), ("CK+48", "data/ckplus-kaggle/manifest.csv")]:
        counts = torch.zeros(2, 7, 7, dtype=torch.long)
        for x, y in DataLoader(Faces(path, "test"), batch_size=64):
            score, pred = (model(x.to(device)).cpu()/policy["temperature"]).softmax(1).max(1)
            idx = y*7 + pred
            for matrix, indices in zip(counts, (idx, idx[score >= policy["threshold"]])):
                matrix += torch.bincount(indices, minlength=49).reshape(7, 7)
        print(name, counts.sum((1,2)), counts.diagonal(dim1=1,dim2=2).sum(1), flush=True)
        results[name] = counts.tolist()
epochs = [json.loads(line) for line in (root/"train.jsonl").read_text().splitlines()]
Path("reports/current.json").write_text(json.dumps(dict(classes=CLASSES, policy=policy,
    datasets=results, training=[e for e in epochs if "validation_accuracy" in e]), indent=2)+"\n")
