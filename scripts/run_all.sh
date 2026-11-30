#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/etl_spark.py
python src/segmentation.py
python src/review_model.py
python src/export_tableau.py
python -m src.nl2sql.evaluate --gold-only
echo "Done. For the LLM eval: export ANTHROPIC_API_KEY=... && python -m src.nl2sql.evaluate"
