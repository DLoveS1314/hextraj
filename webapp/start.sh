#!/bin/bash
set -e

WEBAPP_DIR="/home/dls/data/ISCAS_CODE/hextraj/webapp"
CONDA_ENV="pytorch2.0"

source /home/dls/anaconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

cd "$WEBAPP_DIR"

echo "===== MixTRAJ Web Application ====="
echo "本地访问: http://localhost:8000"
echo "远程访问: http://39.96.215.94:15175"
echo ""

python start_server.py
