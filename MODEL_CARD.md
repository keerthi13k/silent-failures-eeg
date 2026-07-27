# Model Card

## Models under study (frozen, not trained by this project)

### BIOT
- **Source:** official pretrained checkpoint, https://github.com/ycq091044/BIOT
- **Role:** frozen encoder; only a linear head trained on top (see `models/backbones.py`).
- **Why frozen:** isolates the domain-gap result to the pretrained representation itself, not to how this project happened to fine-tune it (see design log for the full trade-off discussion).

### LaBraM
- **Source:** official pretrained checkpoint, https://github.com/935963004/LaBraM
- **Role:** frozen encoder; only a linear head trained on top.
- **Why included alongside BIOT:** BIOT and LaBraM differ in pretraining corpus diversity — this is the basis of H3, which tests whether pretraining diversity (not just accuracy) predicts how predictable a model's domain-gap degradation is.

## Baseline (trained by this project)

### EEGNet
- **Source:** standard architecture (Lawhern et al., 2018), implemented from scratch, trained end-to-end on CHB-MIT only.
- **Role:** the no-pretraining control. Every claim about "foundation models help/don't help under shift" is only meaningful relative to this baseline.

## What this project adds on top of these models
- An MMD-based, label-free domain-gap diagnostic computed on frozen embeddings (`diagnostics/mmd.py`).
- A closed-form CORAL correction fit only on unlabeled target embeddings (`correction/coral.py`).

## Intended use
Research/academic use only — a methodology and reproducibility study, not a clinical decision-support tool. Not validated for, and not intended for, clinical deployment.

## Out-of-scope uses
Any real-time or clinical seizure detection use. Any claim of generalization to institutions, populations, or EEG hardware beyond CHB-MIT and Siena specifically.
