#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cp -r "$SAM3_SOURCE/sam3" "$ROOT/.venv/lib/python3.12/site-packages/"
python -c 'import sam3, pycocotools; from mdm.model.v2 import MDMModel'
