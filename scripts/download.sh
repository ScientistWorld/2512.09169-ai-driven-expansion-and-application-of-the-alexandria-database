#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~2.8 GB
# Estimated disk usage after extraction: ~2.8 GB
#
# Downloads:
# 1. JARVIS Materials Project 84K dataset (~456 MB) - formation energies
# 2. Alexandria flattened CSV (~1.4 GB)
# 3. Alexandria official JSON structure shard (~59 MB)
# 4. Matra-Genoa public generated CIF archive (~661 MB)
# 5. Public MatGL M3GNet PES model (~2 MB)
# These datasets are used for training the stability prediction model.

set -e

cd /home/user

# Create data directories
mkdir -p data/downloads checkpoints

# ============================================================
# 1. Download JARVIS Materials Project 84K dataset
# This ColabFit dataset contains ~83K DFT-calculated materials
# with formation energies and crystal structures.
# Direct download from HuggingFace (public, no auth needed)
# Size: ~456 MB
# ============================================================
JARVIS_FILE="data/downloads/jarvis_84k.parquet"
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
# Size: ~1.4 GB
# ============================================================
ALEXANDRIA_FILE="data/downloads/alexandria.csv"
if [ ! -f "$ALEXANDRIA_FILE" ] || [ $(stat -c%s "$ALEXANDRIA_FILE") -lt 1000000 ]; then
    echo "Downloading Alexandria dataset..."
    wget -q -O "$ALEXANDRIA_FILE" \
        "https://huggingface.co/datasets/thor1/Alexandria/resolve/main/alexandria_df_final.csv"
    echo "Downloaded Alexandria dataset: $(stat -c%s $ALEXANDRIA_FILE) bytes"
else
    echo "Alexandria dataset already exists ($(stat -c%s $ALEXANDRIA_FILE) bytes), skipping..."
fi

# ============================================================
# 3. Download one official Alexandria PBE JSON structure shard
# This contains full pymatgen ComputedStructureEntry records with real
# DFT-relaxed structures and e_above_hull labels.
# Direct download from the Alexandria database (public, no auth needed)
# Size: ~59 MB
# ============================================================
ALEXANDRIA_JSON="data/downloads/alexandria_00000.json.bz2"
if [ ! -f "$ALEXANDRIA_JSON" ] || [ $(stat -c%s "$ALEXANDRIA_JSON") -lt 1000000 ]; then
    echo "Downloading Alexandria official JSON structure shard..."
    wget -q -O "$ALEXANDRIA_JSON" \
        "https://alexandria.icams.rub.de/data/pbe/2025.07.02/alexandria_00000.json.bz2"
    echo "Downloaded Alexandria JSON shard: $(stat -c%s $ALEXANDRIA_JSON) bytes"
else
    echo "Alexandria JSON shard already exists ($(stat -c%s $ALEXANDRIA_JSON) bytes), skipping..."
fi

# ============================================================
# 4. Download public Matra-Genoa generated CIF archive
# Direct download from Figshare (public, no auth needed)
# Size: ~661 MB
# ============================================================
MATRA_ARCHIVE="data/downloads/MatraGenoa3M.tar.gz"
if [ ! -f "$MATRA_ARCHIVE" ] || [ $(stat -c%s "$MATRA_ARCHIVE") -lt 1000000 ]; then
    echo "Downloading Matra-Genoa generated CIF archive..."
    wget -q -O "$MATRA_ARCHIVE" \
        "https://ndownloader.figshare.com/files/51907220"
    echo "Downloaded Matra-Genoa archive: $(stat -c%s $MATRA_ARCHIVE) bytes"
else
    echo "Matra-Genoa archive already exists ($(stat -c%s $MATRA_ARCHIVE) bytes), skipping..."
fi

# ============================================================
# 5. Download MatGL M3GNet PES model
# Public HuggingFace model used for real MLIP pre-relaxation in the reduced
# workflow. The paper reports Orb-v2 and historical M3GNet variants; this
# public M3GNet/MatGL PES keeps the same relaxation stage executable.
# Size: ~2 MB
# ============================================================
MATGL_DIR="data/downloads/matgl/M3GNet-PES-MatPES-PBE-2025.2"
mkdir -p "$MATGL_DIR"
if [ ! -f "$MATGL_DIR/model.pt" ] || [ ! -f "$MATGL_DIR/state.pt" ] || [ ! -f "$MATGL_DIR/model.json" ]; then
    echo "Downloading MatGL M3GNet PES model..."
    wget -q -O "$MATGL_DIR/model.pt" \
        "https://huggingface.co/materialyze/M3GNet-PES-MatPES-PBE-2025.2/resolve/main/model.pt"
    wget -q -O "$MATGL_DIR/state.pt" \
        "https://huggingface.co/materialyze/M3GNet-PES-MatPES-PBE-2025.2/resolve/main/state.pt"
    wget -q -O "$MATGL_DIR/model.json" \
        "https://huggingface.co/materialyze/M3GNet-PES-MatPES-PBE-2025.2/resolve/main/model.json"
    echo "Downloaded MatGL M3GNet PES model to $MATGL_DIR"
else
    echo "MatGL M3GNet PES model already exists, skipping..."
fi

echo "Download complete!"
