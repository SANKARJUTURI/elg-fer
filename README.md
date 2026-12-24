# ELG-FER v1.2.1

[Open the app](https://sankarjuturi.github.io/elg-fer/) · [Evaluation results](https://sankarjuturi.github.io/elg-fer/metrics.html)

The classifier estimates visible expressions. Its scores cannot establish what a person feels.

Select **Full screen** during webcam use. Choose **Exit full screen** or press Escape to return. Desktop also supports F11. Front cameras are mirrored and phone rear cameras keep their natural orientation. Fullscreen previews crop the edges when the camera and screen proportions differ.

## Epoch 4 results

The full ELG-FER model classified **4,348 of 6,792 test images correctly (64.02%)** after four epochs of RAF-DB fine-tuning. The browser and desktop app still use the class-balanced v1.1.0 checkpoint.

| Test set | Images | Accuracy | Macro F1 |
|---|---:|---:|---:|
| FER2013 | 3,589 | 51.10% | 44.43% |
| RAF-DB Basic | 3,068 | 79.24% | 69.99% |
| CK+48 | 135 | 61.48% | 49.93% |
| Pooled | 6,792 | 64.02% | 55.24% |

[Cross-dataset results and confusion matrices](reports/epoch4/report.md) · [CSV](reports/epoch4/metrics.csv) · [JSON](reports/epoch4/metrics.json)

The full run started from the FER2013 and CK+48 class-balanced checkpoint. Three additional full models each trained on a single source from ImageNet initialization. Only their off-diagonal results measure transfer. Pooling counts each test image once per model. Across all six transfer directions, each image is evaluated twice. CK+48 omits contempt and has no neutral targets. Macro scores average only classes present in the target.

### Repeat the experiment

Use an activated Python environment on an MPS-enabled Mac. Supply the original class-balanced checkpoint at `runs/class-balance/elg.pt`. Obtain datasets under their respective terms. These experiments use the [RAF-DB Kaggle variant](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset) for noncommercial research and a CK+48 mirror. Extract RAF-DB under `data/raf-kaggle/` with the label CSVs beside `DATASET/`. Place CK+48 class folders inside `data/ckplus-kaggle/CK+48/`.

```sh
mkdir -p runs/fer-verified
python -m elg_fer.prepare fer2013 data/fer2013/fer2013.csv runs/fer-verified/fer.csv
PYTHONPATH=. python experiments/prepare_raf.py
python experiments/prepare_ck.py
zsh experiments/run.sh
```

The runner writes numbered checkpoints under `runs/epoch4/` and replaces the aggregate reports under `reports/epoch4/`. It evaluates epoch 4 even when an earlier epoch scored higher on validation. Training uses class-balanced focal loss without a teacher during these four epochs. RAF-DB reserves a stratified 10% of training for validation and removes exact decoded duplicates, giving the test set priority. CK+48 splits by subject. FER2013 uses PublicTest for validation and PrivateTest for testing.

## Architecture

![Desktop inference pipeline with local and global features, gated fusion and attention](ELG-FER-architecture.svg)

[High-resolution PNG](ELG-FER-architecture.png)

## Reproduce the charts and offline package

After setup, run these commands from the repository root.

```sh
python -m elg_fer --version
python visualize.py reports/fer2013-pilot --show
python visualize.py reports/fer2013-full-data
python render_metrics.py
```

Charts are saved in each report directory under `plots/`. Run `python evaluate_current.py` with the local datasets and checkpoint to regenerate `reports/current.json` before rendering a new evaluation.

On an Apple silicon Mac with the project dependencies and Tk in .venv312, build the desktop release from the repository root. The checkpoint must be available at `runs/class-balance/elg.pt`.

```sh
.venv312/bin/python -m pip install --target dist/build-tools pyinstaller==6.22.3
bash desktop/build.sh
```

The result is `dist/ELG-FER.dmg`.

## Setup

Use Python 3.10 or newer. The desktop app also requires a Python installation with Tk support. Check with `python -c "import tkinter"`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare data

Obtain the datasets from their distributors. Keep the raw data and generated manifests under `data/`.

```sh
python -m elg_fer.prepare fer2013 data/fer2013.csv data/fer.csv
python -m elg_fer.prepare rafdb data/raf/EmoLabel/list_patition_label.txt data/raf/Image/aligned data/raf.csv
python -m elg_fer.prepare ckplus data/ck/Emotion data/ck/cohn-kanade-images data/ck.csv
```

- FER2013 uses Training, PublicTest, and PrivateTest for training, validation, and testing. The importer decodes the original pixels into PNGs. [FER2013 release and partitions](https://github.com/microsoft/FERPlus)
- RAF-DB Basic uses the official test partition and reserves a seeded, stratified 10% of the official training partition for validation. [RAF-DB label file and class mapping](https://github.com/yaoing/DAN/blob/main/rafdb.py)
- CK+ uses the first and annotated peak frames of the eligible sequences, assigns neutral to the onset frames, and omits contempt sequences. A seeded subject-level split keeps all frames and sequences from each subject together, approximately 70/15/15 by subject. Pass a cropped CK+ image tree with original relative paths for face-only experiments. [CK+ dataset paper](https://www.jeffcohn.net/wp-content/uploads/2020/02/CVPR2010_CK2.pdf.pdf)

You can also supply a CSV manifest with `path,label,split` columns. Paths are absolute or relative to the manifest. Use the seven lowercase class names listed above and the split names `train`, `val`, and `test`. Supply face crops for consistency with app inference.

## Train

Train a ResNet-50 teacher on the source dataset and pass its saved checkpoint to the student. `--pretrained` downloads ImageNet initialization weights on first use. Use `--initial-checkpoint` to start from saved weights of the same variant with a fresh optimizer. The best validation-accuracy checkpoint is retained. Use `--device cuda` for CUDA or `--device mps` for Apple GPU training.

```sh
python -m elg_fer train data/fer.csv runs/teacher.pt --variant teacher --pretrained
python -m elg_fer train data/fer.csv runs/elg.pt --teacher runs/teacher.pt --pretrained
```

The student takes 128×128 RGB crops and uses the final two MobileNetV4 Hybrid Medium feature stages. L-LFE uses a residual depthwise and pointwise convolution on the higher-resolution branch. L-GIA pools the lower-resolution feature map and uses multihead attention to associate spatial tokens. AGFF learns a spatial and channel gate to combine the branches. E-ACMix blends depthwise convolution with channel attention. Class-balanced focal loss uses effective class counts. Distillation combines that loss with temperature-scaled KL divergence against the frozen teacher's logits. These module designs and the ResNet-50 choice fill in details left open by Doc1. [MobileNetV4 Hybrid Medium model card](https://huggingface.co/timm/mobilenetv4_hybrid_medium.ix_e550_r256_in1k)

## Evaluate and compare

```sh
python -m elg_fer evaluate runs/elg.pt data/fer.csv data/raf.csv data/ck.csv
python -m elg_fer train data/fer.csv runs/no-gate.pt --variant no-gate --teacher runs/teacher.pt --pretrained
python -m elg_fer evaluate runs/no-gate.pt data/fer.csv
```

The first command reports held-out FER2013 performance and cross-dataset transfer to RAF-DB and CK+. Repeat training with each dataset as the source to measure its in-domain performance and transfer in the other directions. Compare `full`, `backbone`, `no-local`, `no-global`, `no-mix`, `no-gate`, `no-distillation`, and `cross-entropy` with matching splits and settings. Omit `--teacher` for `no-distillation`. The backbone-only variant uses a pooled feature map and classifier. Use the ResNet-50 checkpoint as a reference for model size and latency. Doc1 does not identify the parent implementation needed for a direct reproduction of that comparison.

Evaluation emits JSON with accuracy, per-class and aggregate precision/recall/F1, a confusion matrix, parameter count, traced FLOP estimate and uncounted operators, and warmed CPU p50/p95 model-forward latency. Macro averages use classes present in the target split. The FLOP estimate uses fvcore's convention of counting one fused multiply-add as one FLOP. Latency is batch size one and excludes face detection and preprocessing.

Use `evaluate --device mps` or `evaluate --device cuda` to accelerate dataset classification. Latency still runs on CPU. Set `--threads 1` to benchmark with the desktop app's default thread count.

## Run the desktop app on Windows, macOS or Linux

For a packaged build, extract the entire archive and keep its contents together. Open `ELG-FER.exe` on Windows, `ELG-FER.app` on macOS or run `./ELG-FER` inside the extracted Linux folder. Use a build matching your CPU architecture. Allow camera access when using the webcam.

To run from the repository, use Python 3.12 with Tk (on Ubuntu install `python3-tk` and `python3-venv`). In a fresh virtual environment, run these commands from the repository root.

```sh
python -m pip install -r desktop/requirements.txt
python -m elg_fer.app --self-test
python -m elg_fer.app
```

The default app uses the ONNX models and confidence policy in `web/` on CPU. It works offline without a training checkpoint. The self-test runs both models without opening a window or accessing your camera.

### Build native packages

Run **Actions → Build desktop apps → Run workflow** on GitHub to produce separate Windows, macOS and Linux artifacts. Each job runs the packaged self-test before uploading. For a local build, run these commands on the target OS in the desktop environment.

```sh
python -m pip install "pyinstaller>=6.10,<7"
python desktop/build.py
```

Archives appear in `dist/portable/`. Linux builds target compatible glibc systems. Windows builds are unsigned and macOS builds are ad hoc signed without notarization. OS security prompts may appear.

### Optional PyTorch checkpoints

With the full project dependencies installed, supply a checkpoint explicitly.

```sh
python -m elg_fer.app runs/elg.pt
```

Open a photo or start the webcam. The app checks YuNet's face detection score and facial landmarks before running the expression classifier. Accepted faces show a predicted expression with its model score or **Expression uncertain**. The app uses the checkpoint's confidence policy when available and a 60% score cutoff for older checkpoints. It runs on CPU using the supplied checkpoint. Images and webcam frames stay local. [OpenCV Zoo YuNet model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

If you have the local checkpoint fine-tuned with more FER2013 examples of anger, fear, and sadness, run:

```sh
python -m elg_fer.app runs/class-balance/elg.pt
```

The included macOS launcher expects this project at `~/Desktop/Project`, a Python environment at `.venv312`, and the local checkpoint at `runs/class-balance/elg.pt`. Training checkpoints and datasets are excluded from the repository.

## Browser image tester

Choose a photo or start the webcam in the browser tester. YuNet checks for faces before the model fine-tuned on FER2013 and CK+48 classifies the accepted crops. Processing stays in the browser. Models preload unless the browser signals data saver mode. The classifier uses WebGPU when available and falls back to WebAssembly. Photo and webcam labels show each face’s predicted expression and model score. Group photos display results as each face is processed. On phones, use Switch camera to alternate between front and rear cameras. [Live ELG-FER image tester](https://sankarjuturi.github.io/elg-fer/) · [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)

To rebuild the browser model after training, install `onnx` in the project Python environment and run the following command. The export writes the model and its matching confidence policy.

```sh
python -m web.export_model runs/class-balance/elg.pt web/elg-fer.onnx
```
