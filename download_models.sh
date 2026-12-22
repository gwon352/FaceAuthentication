#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models

get_model() {
  local filename="$1" sha="$2" url="$3"
  if [[ -f "models/$filename" ]] && echo "$sha  models/$filename" | sha256sum --check --status; then
    echo "[OK] $filename already downloaded and verified"
    return
  fi
  echo "[DOWNLOAD] $filename"
  curl -fL --retry 3 --connect-timeout 20 --output "models/$filename.tmp" "$url"
  if ! echo "$sha  models/$filename.tmp" | sha256sum --check --status; then
    rm -f "models/$filename.tmp"
    echo "[ERROR] Model SHA256 mismatch: $filename" >&2
    exit 1
  fi
  mv "models/$filename.tmp" "models/$filename"
  echo "[OK] SHA256 verified: $filename"
}

get_model \
  'face_detection_yunet_2023mar.onnx' \
  '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4' \
  'https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx'

get_model \
  'face_recognition_sface_2021dec.onnx' \
  '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79' \
  'https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx'

echo "All models are ready."
