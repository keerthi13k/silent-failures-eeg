# Related Work / Literature Audit

This is the working audit trail behind the paper's Related Work section. Recorded here so the novelty claim is traceable, not asserted — every closely related paper found during the design phase, and exactly how this project differs.

**IMPORTANT — verify before final submission:** this audit was performed via web search during project design (mid-2026) and is not a substitute for a fresh, systematic search immediately before submission. Fast-moving subfields like this one can produce new, closely overlapping work within weeks.

## Closest related papers

**"Pretrained, Frozen, Still Leaking: Auditing Cross-Encoder Attribute Transfer in EEG Foundation Models"**
Uses the same frozen checkpoints (BIOT, LaBraM, EEGPT) and CHB-MIT in a cross-dataset evaluation, but the research question is privacy/attribute leakage (membership inference, attribute linkage across encoders) — not task-performance degradation, MMD-based domain-gap estimation, or a correction method. Cite explicitly and distinguish clearly in the paper.

**"Explainable AI-Enhanced Ensemble Protocol... Zero-False-Alarm Seizure Detection from EEG"**
Performs CHB-MIT → Siena external validation, achieving strong cross-dataset generalization — but with gradient-boosted trees on hand-engineered features, not foundation model embeddings, and with no MMD/CORAL/domain-gap-prediction framing. Useful as a related-work citation and an existing false-alarms-per-hour benchmark for this exact dataset pair.

**CSBrain, HEAR, LUNA, CRIA** (EEG foundation model architecture papers)
Report CHB-MIT/Siena benchmark numbers as part of proposing new pretraining architectures — not auditing existing frozen models' cross-institution generalization via a label-free domain-gap predictor.

**General EEG-FM survey literature (e.g. Feb 2026 review)**
Repeatedly names cross-domain/cross-institution generalization as an open challenge, and notes that linear probes of frozen backbones often underperform full fine-tuning while foundation models only match or slightly surpass lightweight specialist baselines after domain-adapted fine-tuning, and that pretraining diversity — not scale alone — drives generalization. This project directly and empirically tests that last claim (H3) rather than only citing it.

## What no found paper does (the actual gap this project targets)
No paper combines: frozen EEG foundation model embeddings + MMD-based label-free domain-gap estimation + CORAL correction + genuine CHB-MIT → Siena cross-institution external validation + a direct empirical test of the pretraining-diversity-vs-scale claim.

## Adjacent, previously-considered, ultimately-avoided directions
(Kept here so the "why we didn't do X" reasoning isn't lost — see the full multi-round design discussion for detail.)
- New EEG-FM pretraining/architectures — saturated, resource-mismatched for a solo 3-month project.
- EEG-FM test-time adaptation under distribution shift — a systematic benchmark for exactly this (NeuroAdapt-Bench) already exists.
- EEG uncertainty-under-dataset-shift — already directly published (Oslo group, AI in Medicine, Feb 2026).
- EEG-FM transfer to clinical differential diagnosis — already explored (PRISM, 2026).
