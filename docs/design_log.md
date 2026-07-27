# Design Log

A running record of methodological decisions and the trade-offs behind them. Kept deliberately in the repo (not just in a private notebook) — reviewers and interviewers can see not just what was decided, but why, and what was explicitly rejected.

## Frozen linear probing vs. full fine-tuning
**Decision:** encoders are always frozen; only a linear head is trained.
**Rejected alternative:** full fine-tuning, which likely yields higher raw accuracy.
**Reasoning:** full fine-tuning entangles the domain-gap result with the fine-tuning procedure itself — a reviewer could reasonably attribute any observed degradation (or correction) to how the fine-tuning was done, not to the pretrained representation. Frozen probing isolates the variable this project actually studies. Fine-tuning is reported only as a supplementary ablation, clearly labeled as such, not as the primary result.

## Closed-form CORAL vs. a learned deep adaptation network
**Decision:** CORAL, a five-line closed-form second-order statistics alignment.
**Rejected alternative:** a learned domain-adaptation network, which could plausibly recover more of the degradation.
**Reasoning:** a learned network needs its own training loop, its own hyperparameter search, and its own overfitting risk on a single target dataset — it would stop being a "near-zero-cost diagnostic correction" and become a second research project, well outside the frozen 3-month, free-tier-GPU budget. CORAL is well-understood, citable, fully deterministic, and unit-testable in isolation (see `tests/test_coral.py`).

## Dataset choice: CHB-MIT → Siena, not TUH EEG Corpus
**Decision:** CHB-MIT (source) and Siena (target), both immediately downloadable from PhysioNet with no registration.
**Rejected alternative:** TUH EEG Corpus, which has a larger and more diverse patient population but requires a registration/access-request process.
**Reasoning:** under a genuinely tight 3-month solo timeline, any delay in the access-request pipeline directly eats the project's clock with no way to recover it. CHB-MIT/Siena still provide a real, uncontrolled institutional shift (different age population, different hardware, different institution) sufficient to test all four hypotheses.

## Two foundation models (BIOT, LaBraM), not three or four
**Decision:** two open-weight models.
**Rejected alternative:** including CBraMod, EEGPT, or others for a broader sweep.
**Reasoning:** two models, chosen specifically because they differ in pretraining corpus diversity, is sufficient to test H3. Each additional model adds real engineering integration time (montage/sampling-rate matching, checkpoint-specific quirks) without changing the core claim — this project optimizes for depth and rigor on a bounded comparison, not breadth.

## Metrics: including false-alarms-per-hour, not just AUROC/AUPRC
**Decision:** report the domain-standard clinical metric (false alarms per hour) alongside standard ML metrics.
**Reasoning:** aggregate AUROC can look strong while remaining clinically unusable if the false-alarm rate is high — reporting only the ML-native metric would understate a real failure mode a domain-expert reviewer (e.g. an IEEE TBME reviewer) would immediately ask about.

## Statistics: bootstrap CIs and Holm-Bonferroni by default, no bare point estimates
**Decision:** every reported number carries a confidence interval; every multi-comparison table is corrected for multiple comparisons.
**Reasoning:** CHB-MIT (23 patients) and Siena (14 patients) are small cohorts — point estimates alone would overstate certainty. This is treated as non-negotiable, not an optional nicety, given the sample sizes involved.

## Explainability: one supporting figure, not a second contribution
**Decision:** a single band-ablation figure on residual post-correction errors.
**Reasoning:** deeper explainability work was deliberately scoped out during the novelty audit and design freeze (see `docs/related_work.md` and the frozen hypothesis list in the paper's Methods) — this project answers a generalization question, not an interpretability one, and scope discipline was an explicit goal from the point the design was frozen.
