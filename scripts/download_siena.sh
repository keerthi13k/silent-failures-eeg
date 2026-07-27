#!/usr/bin/env bash
# Downloads the Siena Scalp EEG Database from PhysioNet into
# data/raw/siena. This dataset is used ONLY for external validation —
# never for training or model selection (see configs/data.yaml).
set -euo pipefail

DEST="data/raw/siena"
mkdir -p "$DEST"

echo "Downloading Siena Scalp EEG Database to $DEST ..."
wget -r -N -c -np -nH --cut-dirs=4 \
    -P "$DEST" \
    https://physionet.org/files/siena-scalp-eeg/1.0.0/

echo "Done. Verify patient folders (PN00, PN01, ...) exist under $DEST"
