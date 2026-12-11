"""Export the trained classifier for browser inference."""
import argparse

import torch

from elg_fer.model import SIZE, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.checkpoint)
    torch.onnx.export(
        model, torch.zeros(1, 3, SIZE, SIZE), args.output,
        input_names=["image"], output_names=["logits"], opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    main()
