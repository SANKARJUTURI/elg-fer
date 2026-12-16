import argparse
import json
import math
from pathlib import Path
import time

from fvcore.nn import FlopCountAnalysis
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import __version__
from .data import Faces
from .model import ABLATIONS, CLASSES, SIZE, build, load_model


@torch.inference_mode()
def predictions(model, loader, device):
    truth, predicted = [], []
    for images, labels in loader:
        truth.extend(labels.tolist())
        predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
    return truth, predicted


def train(args):
    if args.epochs < 1 or args.temperature <= 0 or not 0 <= args.alpha <= 1:
        raise ValueError("Use positive epochs and temperature and alpha between zero and one")
    if args.teacher and args.variant in {"teacher", "no-distillation"}:
        raise ValueError(f"Do not supply --teacher for {args.variant}")
    torch.manual_seed(args.seed)
    training = Faces(args.manifest, "train", training=True)
    validation = Faces(args.manifest, "val")
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    if args.initial_checkpoint:
        model = load_model(args.initial_checkpoint, args.device, expected_variant=args.variant)
    else:
        model = build(args.variant, args.pretrained).to(args.device)
    if args.teacher:
        teacher = load_model(args.teacher, args.device)
    counts = torch.bincount(torch.tensor(training.targets), minlength=len(CLASSES))
    observed = counts > 0
    weights = torch.zeros(len(CLASSES))
    weights[observed] = -0.001 / torch.expm1(counts[observed] * math.log(0.999))
    weights = (weights * observed.sum() / weights.sum()).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(args.epochs):
        model.train()
        total_loss = torch.zeros((), device=args.device)
        seen = 0
        for batch, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(args.device), labels.to(args.device)
            logits = model(images)
            ce = F.cross_entropy(logits, labels, reduction="none")
            if args.variant in {"teacher", "cross-entropy"}:
                loss = ce.mean()
            else:
                loss = (weights[labels] * (1 - (-ce).exp()).square() * ce).mean()
            if args.teacher:
                temperature = args.temperature
                with torch.no_grad():
                    teacher_probabilities = (teacher(images) / temperature).softmax(1)
                distillation = F.kl_div((logits / temperature).log_softmax(1),
                                        teacher_probabilities, reduction="batchmean")
                loss = (1 - args.alpha) * loss + args.alpha * temperature ** 2 * distillation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(labels)
            seen += len(labels)
            if args.log_every and batch % args.log_every == 0 and batch < len(train_loader):
                print(json.dumps({"epoch": epoch + 1, "batch": batch, "batches": len(train_loader),
                                  "train_loss_so_far": total_loss.item() / seen}), flush=True)
        truth, predicted = predictions(model.eval(), val_loader, args.device)
        accuracy = sum(actual == guess for actual, guess in zip(truth, predicted)) / len(truth)
        print(json.dumps({"epoch": epoch + 1, "train_loss": total_loss.item() / len(training),
                          "validation_accuracy": accuracy}), flush=True)
        if getattr(args, "save_every_epoch", False):
            torch.save({"model": model.state_dict(), "variant": args.variant,
                        "classes": list(CLASSES), "size": SIZE},
                       output.with_suffix(f".epoch{epoch+1}.pt"))
        if accuracy > best:
            best = accuracy
            temporary = output.with_suffix(output.suffix + ".tmp")
            torch.save({"model": model.state_dict(), "variant": args.variant,
                        "classes": list(CLASSES), "size": SIZE}, temporary)
            temporary.replace(output)


@torch.inference_mode()
def latency(model, sample, repeats):
    for _ in range(10):
        model(sample)
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(sample)
        elapsed.append((time.perf_counter() - start) * 1000)
    elapsed.sort()
    return {"p50_ms": elapsed[math.ceil(repeats * 0.50) - 1],
            "p95_ms": elapsed[math.ceil(repeats * 0.95) - 1]}


def evaluate(args):
    if args.repeats < 1:
        raise ValueError("Latency measurement requires at least one repeat")
    model = load_model(args.checkpoint)
    sample = torch.zeros(1, 3, SIZE, SIZE)
    analysis = FlopCountAnalysis(model, sample).unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)
    with torch.no_grad():
        estimated_flops = analysis.total()
    result = {
        "checkpoint": args.checkpoint,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "estimated_flops": estimated_flops,
        "uncounted_operators": dict(analysis.unsupported_ops()),
        "cpu_latency": latency(model, sample, args.repeats),
        "cpu_threads": torch.get_num_threads(),
        "classification_device": args.device,
        "datasets": [],
    }
    model.to(args.device)
    for manifest in args.manifests:
        dataset = Faces(manifest, args.split)
        loader = DataLoader(dataset, batch_size=args.batch_size)
        truth, predicted = predictions(model, loader, args.device)
        # Macro averages should reflect classes present in the target split.
        present = sorted(set(truth))
        report = classification_report(truth, predicted, labels=present,
                                       target_names=[CLASSES[i] for i in present],
                                       zero_division=0, output_dict=True)
        result["datasets"].append({
            "manifest": manifest, "split": args.split, "samples": len(truth),
            "accuracy": sum(actual == guess for actual, guess in zip(truth, predicted)) / len(truth),
            "classification_report": report,
            "confusion_matrix_order": CLASSES,
            "confusion_matrix": confusion_matrix(truth, predicted, labels=range(len(CLASSES))).tolist(),
        })
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate ELG-FER")
    parser.add_argument("--version", action="version", version=f"ELG-FER {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("manifest")
    training.add_argument("output")
    training.add_argument("--variant", choices=(*ABLATIONS, "teacher"), default="full")
    training.add_argument("--teacher")
    initialization = training.add_mutually_exclusive_group()
    initialization.add_argument("--pretrained", action="store_true")
    initialization.add_argument("--initial-checkpoint", help="Start a new training run from saved weights.")
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--lr", type=float, default=0.0003)
    training.add_argument("--alpha", type=float, default=0.5)
    training.add_argument("--temperature", type=float, default=4)
    training.add_argument("--device", default="cpu")
    training.add_argument("--log-every", type=int, default=0,
                          help="Log progress every N batches. Zero logs only completed epochs.")
    training.add_argument("--save-every-epoch", action="store_true",
                          help="Also save numbered checkpoints for fixed-epoch evaluation.")
    training.set_defaults(run=train)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint")
    evaluation.add_argument("manifests", nargs="+")
    evaluation.add_argument("--split", choices=("val", "test"), default="test")
    evaluation.add_argument("--repeats", type=int, default=100)
    evaluation.add_argument("--device", default="cpu",
                            help="Device for classification metrics. Latency is always measured on CPU.")
    evaluation.set_defaults(run=evaluate)
    for command in (training, evaluation):
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive")
    if args.command == "train" and args.log_every < 0:
        parser.error("Logging interval must be nonnegative")
    torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
