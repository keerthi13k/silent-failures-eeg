# Silent Failures: A Label-Free Predictor of Cross-Institution Generalization Gaps in Pretrained EEG Foundation Models

![CI](https://github.com/<YOUR_USERNAME>/silent-failures-eeg/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

**Status: Week 1 of 11 — repo scaffolding, core statistical methods, and CI in place. Data/model integration begins Week 2.**

## What this project asks

Pretrained EEG foundation models (BIOT, LaBraM, and others) are typically evaluated on same-consortium splits that understate real deployment risk. This project asks four questions:

- **H1:** Does performance meaningfully degrade under genuine cross-institution shift (CHB-MIT → Siena — different population, different hardware, different institution) relative to within-consortium validation?
- **H2:** Is that degradation predictable *without any target-site labels*, from an unsupervised domain-gap score (Maximum Mean Discrepancy between source and target embeddings)?
- **H3:** Do BIOT and LaBraM — which differ in pretraining corpus diversity — show different domain-gap-to-degradation relationships? (A direct empirical test of a claim from a 2026 EEG-FM survey that pretraining diversity, not just scale, drives generalization.)
- **H4:** Does a near-zero-cost, closed-form correction (CORAL feature alignment, fit only on unlabeled target embeddings) partially recover the degradation?

Full experimental design, hypotheses, and the reasoning behind every methodological choice (including trade-offs explicitly *not* taken for the sake of a slightly higher accuracy number) are in [`docs/design_log.md`](docs/design_log.md).

## Why this matters

Almost every EEG foundation model paper reports strong results on tasks like motor imagery, sleep staging, or emotion recognition — but evaluates cross-dataset generalization using splits drawn from the same data-collection consortium. Whether these models' claimed gains hold up under a genuinely independent institution, and whether that failure can be anticipated *before* collecting any labels at the new site, is a materially different and underexamined question. See `docs/related_work.md` for the literature audit that established this gap.

## Repository structure

```
src/silent_failures/
├── data/            # windowing/labeling (tested, implemented) + dataset loaders (Week 2)
├── models/          # BIOT/LaBraM/EEGNet wrappers (interfaces now, implementation Week 4)
├── diagnostics/      # MMD domain-gap estimator — implemented and tested
├── correction/       # CORAL alignment — implemented and tested
└── eval/             # metrics, bootstrap CIs, significance testing — implemented and tested

configs/              # every hyperparameter and path lives here, not in code
tests/                # pytest suite — currently 26 tests, all passing
scripts/              # data download scripts (CHB-MIT, Siena — both public, no registration needed)
docs/                 # design log, related work audit, reproducibility checklist
```

## Reproduce

```bash
git clone https://github.com/<YOUR_USERNAME>/silent-failures-eeg.git
cd silent-failures-eeg
conda env create -f environment.yml
conda activate silent-failures-eeg
pip install -e ".[models,dev]"

# run the current test suite (data/model integration still in progress — see Status above)
pytest

# once Weeks 2-5 are complete:
bash scripts/download_chb_mit.sh
bash scripts/download_siena.sh
python scripts/run_experiment.py --config configs/experiments/h1_h2_audit.yaml
```

## Current test status

```
26 passed in <1s
```
covering the MMD diagnostic, CORAL correction, evaluation metrics, significance testing, and windowing/labeling logic — all runnable today, independent of the (not-yet-integrated) foundation model checkpoints.

## Data and model provenance

See [`DATA_CARD.md`](DATA_CARD.md) and [`MODEL_CARD.md`](MODEL_CARD.md) for dataset access terms, ethics statement, and intended/out-of-scope use.

## Citation

A `CITATION.cff` will be added once the paper is submitted. In the meantime:

```
@misc{silent-failures-eeg,
  title  = {Silent Failures: A Label-Free Predictor of Cross-Institution
            Generalization Gaps in Pretrained EEG Foundation Models},
  author = {[Your Name]},
  year   = {2026},
  note   = {In progress}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
