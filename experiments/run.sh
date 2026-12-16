set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=.
d=runs/epoch4
mkdir -p "$d" reports/epoch4
py=python3
exec 2>>"$d/errors.log"
for name in full CK RAF FER; do
  case $name in
    full|RAF) m=data/raf-kaggle/manifest.csv ;;
    CK) m=data/ckplus-kaggle/manifest.csv ;;
    FER) m=runs/fer-verified/fer.csv ;;
  esac
  train_args=(--pretrained --batch-size 32 --lr 0.0003)
  if [[ $name == full ]]; then train_args=(--initial-checkpoint runs/class-balance/elg.pt --batch-size 16 --lr 0.00005); fi
  $py -m elg_fer train --save-every-epoch "$m" "$d/$name.pt" --epochs 4 --device mps --log-every 100 "${train_args[@]}" > "$d/$name.jsonl"
  $py -m elg_fer evaluate "$d/$name.epoch4.pt" runs/fer-verified/fer.csv data/raf-kaggle/manifest.csv data/ckplus-kaggle/manifest.csv --device mps --threads 1 > "reports/epoch4/$name.json"
done
$py experiments/report.py
$py render_metrics.py
