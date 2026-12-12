# ELG-FER experiments on FER2013

The imported FER2013 release has 28,709 training, 3,589 validation, and 3,589 test images. Validation uses PublicTest and testing uses PrivateTest. [Archive source](https://huggingface.co/datasets/DerrickUnleashed/FER-2013/tree/main)

The original CSV had SHA-256 `3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b`.

## Pilot ablation study

Each run used two epochs, seed 42, batch size 32, AdamW at 0.0003, and ImageNet initialization. The pilot manifest sampled each original partition independently with a fixed seed of 42. It contains 200 training, 50 validation, and 50 test images per class. The best validation-accuracy checkpoint was selected for each model. Distillation used the pilot ResNet-50 teacher, temperature 4, and loss weight 0.5.

| Variant | Accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Estimated MFLOPs | CPU p50 (ms) | CPU p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [ResNet-50 teacher](fer2013-pilot/teacher.json) | 28.57% | 27.22% | 28.57% | 24.59% | 23,522,375 | 1341.9 | 16.1 | 17.1 |
| [ELG-FER](fer2013-pilot/full.json) | 36.29% | 39.16% | 36.29% | 32.91% | 8,743,567 | 315.0 | 32.3 | 36.8 |
| [Backbone only](fer2013-pilot/backbone.json) | 24.86% | 15.66% | 24.86% | 16.27% | 8,655,223 | 312.1 | 33.8 | 35.1 |
| [Without local enhancement](fer2013-pilot/no-local.json) | 36.29% | 38.61% | 36.29% | 34.81% | 8,733,199 | 314.4 | 35.0 | 57.7 |
| [Without global association](fer2013-pilot/no-global.json) | 38.00% | 39.14% | 38.00% | 36.66% | 8,705,263 | 315.0 | 34.0 | 35.2 |
| [Without attention and convolution mixing](fer2013-pilot/no-mix.json) | 37.43% | 35.65% | 37.43% | 33.89% | 8,737,879 | 315.0 | 33.5 | 35.9 |
| [Without adaptive gate](fer2013-pilot/no-gate.json) | 42.86% | 43.23% | 42.86% | 41.57% | 8,725,039 | 313.9 | 33.8 | 35.7 |
| [Without distillation](fer2013-pilot/no-distillation.json) | 34.00% | 32.54% | 34.00% | 31.01% | 8,743,567 | 315.0 | 32.4 | 33.8 |
| [Cross-entropy instead of focal loss](fer2013-pilot/cross-entropy.json) | 37.14% | 36.04% | 37.14% | 33.43% | 8,743,567 | 315.0 | 33.5 | 41.5 |

CPU timings use macOS-27.2.1-arm64-arm-64bit, PyTorch 2.8.0, one thread, one 128×128 image per forward pass, 10 warmups, and 50 timed passes. See the [one-thread benchmark](fer2013-pilot/cpu-single-thread.json) for the table timings and individual evaluation JSON files for the four-thread timings and uncounted FLOP operators.

The ungated variant had the highest measured pilot accuracy. ELG-FER used 62.8% fewer parameters than the ResNet-50 teacher, and its median CPU latency was about twice as high.

## Official PrivateTest split

| Checkpoint | Test images | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| [Pilot ELG-FER](fer2013-pilot/full-official-test.json) | 3,589 | 37.34% | 35.17% | 35.69% | 30.81% |
| [ELG-FER after one full-data epoch](fer2013-full-data/test.json) | 3,589 | 58.01% | 51.74% | 52.93% | 51.50% |

The full-data student started from the pilot student and used its frozen ResNet-50 teacher. The extra epoch used every official FER2013 training image. The optimizer was initialized again at the original learning rate. Validation accuracy was 57.45%. [Training log](fer2013-full-data/train.jsonl)

## Desktop verification and remaining comparisons

The app displayed successive live webcam frames and released the camera after Stop Webcam during the pilot check. It then loaded the full-data checkpoint on CPU and displayed an annotated held-out FER2013 image.

From the project directory, run:

```sh
.venv/bin/python -m elg_fer.app runs/fer2013-full-data/elg.pt
```

The ablations use one seed and a balanced test subset. The exact parent implementation and arrangements for access to RAF-DB Basic and CK+ remain outstanding. The teacher and MobileNetV4 backbone are locally measured references. [RAF-DB access details](https://doi.org/10.1038/s41598-026-38734-x) · [CK+ access details](https://www.jeffcohn.net/resources/)
