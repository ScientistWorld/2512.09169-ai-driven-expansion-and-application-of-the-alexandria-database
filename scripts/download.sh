#!/bin/bash
# Download everything this gym needs. Idempotent; run on a node with internet
# before building the container or submitting jobs.
#
# Estimated download size: ~60 MB (one Alexandria PBE shard)
# Disk usage after download: ~60 MB (+ ~4 GB of graph caches built later
# under checkpoints/_cache/ by the method)
#
# 1. Alexandria PBE shard 00000 (100,000 DFT-relaxed structures with
#    e_above_hull): the only labelled training data of the gym.
#
# The candidate pools are committed in data/pools/ (agent-built from other
# public Alexandria shards; see data/build_train_pool.py), so nothing else is
# fetched. Do not add other Alexandria shards or flattened Alexandria dumps
# here: they contain labels of the evaluation pools.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/downloads

SHARD="data/downloads/alexandria_00000.json.bz2"
SHA256="8eb6e3b46967492e65d17c78b94222aea34b47643eb089d80a36ac7c69a8976e"
if [ ! -f "$SHARD" ] || [ "$(sha256sum "$SHARD" | cut -d' ' -f1)" != "$SHA256" ]; then
    echo "Downloading Alexandria PBE shard 00000..."
    wget -q -O "$SHARD" "https://alexandria.icams.rub.de/data/pbe/2025.07.02/alexandria_00000.json.bz2"
fi
echo "$SHA256  $SHARD" | sha256sum -c -
echo "Download complete."
