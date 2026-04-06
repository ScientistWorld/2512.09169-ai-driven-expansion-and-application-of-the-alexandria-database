#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~1-2 GB
# Estimated disk usage after extraction: ~1-2 GB
#
# Downloads:
# 1. JARVIS Materials Project 84K dataset (~456 MB) - formation energies
# 2. Alexandria dataset (~2 MB CSV, full dataset ~2 GB)
# These datasets are used for training the stability prediction model.

set -e

cd /home/user

# Create data directories
mkdir -p data/jarmat data/alexandria checkpoints

# ============================================================
# 1. Download JARVIS Materials Project 84K dataset
# This ColabFit dataset contains ~83K DFT-calculated materials
# with formation energies and crystal structures.
# Direct download from HuggingFace (public, no auth needed)
# Size: ~456 MB
# ============================================================
JARVIS_FILE="data/jarmat/jarvis_84k.parquet"
if [ ! -f "$JARVIS_FILE" ] || [ $(stat -c%s "$JARVIS_FILE") -lt 1000000 ]; then
    echo "Downloading JARVIS Materials Project 84K dataset..."
    wget -q -O "$JARVIS_FILE" \
        "https://huggingface.co/datasets/colabfit/JARVIS_Materials_Project_84K/resolve/main/co/co_0.parquet"
    echo "Downloaded JARVIS dataset: $(stat -c%s $JARVIS_FILE) bytes"
else
    echo "JARVIS dataset already exists ($(stat -c%s $JARVIS_FILE) bytes), skipping..."
fi

# ============================================================
# 2. Download Alexandria dataset CSV snapshot
# Direct download from HuggingFace (public, no auth needed)
# Size: varies (~2 MB for CSV summary)
# ============================================================
ALEXANDRIA_FILE="data/alexandria/alexandria.csv"
if [ ! -f "$ALEXANDRIA_FILE" ] || [ $(stat -c%s "$ALEXANDRIA_FILE") -lt 1000000 ]; then
    echo "Downloading Alexandria dataset..."
    wget -q -O "$ALEXANDRIA_FILE" \
        "https://huggingface.co/datasets/thor1/Alexandria/resolve/main/alexandria_df_final.csv"
    echo "Downloaded Alexandria dataset: $(stat -c%s $ALEXANDRIA_FILE) bytes"
else
    echo "Alexandria dataset already exists ($(stat -c%s $ALEXANDRIA_FILE) bytes), skipping..."
fi

echo "Download complete!"
