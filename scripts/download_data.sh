#!/usr/bin/env bash
# Downloads the Olist dataset with the Kaggle CLI (pip install kaggle; set up ~/.kaggle/kaggle.json).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
ls data/raw
