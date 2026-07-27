#!/usr/bin/env bash
# Downloads the CHB-MIT Scalp EEG Database from PhysioNet into
# data/raw/chb-mit. No registration/application required — publicly
# and immediately downloadable, which is exactly why this project
# uses it instead of a gated corpus (see design log).
set -euo pipefail

DEST="data/raw/chb-mit"
mkdir -p "$DEST"

echo "Downloading CHB-MIT Scalp EEG Database to $DEST ..."
wget -r -N -c -np -nH --cut-dirs=4 \
    -P "$DEST" \
    https://physionet.org/files/chbmit/1.0.0/

echo "Done. Verify patient folders (chb01, chb02, ...) exist under $DEST"
