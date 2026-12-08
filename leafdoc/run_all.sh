#!/usr/bin/env bash
# Menjalankan seluruh alur: unduh data, persiapan, rekomposisi latar, bobot ImageNet, pelatihan tiga model (S1, S3, S4), aset dashboard.
# Pakai:  bash run_all.sh [folder_hasil]      (di Codeocean: bash run_all.sh /results)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-results}"
mkdir -p "$OUT"
(cd prep && python download_data.py && python prep.py && python recompose.py)
if [ ! -f resnet18_imagenet.pt ]; then
  curl -L -o resnet18-v1-7.onnx https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/resnet/model/resnet18-v1-7.onnx
  python prep/convert_resnet.py resnet18-v1-7.onnx resnet18_imagenet.pt
fi
for SC in s1 s3 s4; do
  python train_final.py --scenario "$SC" --work prep/work --imagenet resnet18_imagenet.pt --out "$OUT"
done
python make_assets.py --work prep/work --res "$OUT" --out assets
