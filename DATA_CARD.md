# Data Card

## CHB-MIT Scalp EEG Database (source / training domain)
- **Population:** 23 pediatric patients with intractable epilepsy, Children's Hospital Boston.
- **Access:** Public, PhysioNet, no registration required.
- **Role in this project:** training and internal validation only. Patients 20-21 held out for validation, 22-23 held out for an in-distribution sanity check (NOT used as the external validation claim — that role belongs to Siena, a genuinely separate institution).
- **De-identification:** already de-identified and released under PhysioNet's terms for secondary research use; this project does not re-identify or attempt to re-identify any subject.
- **Known limitations:** pediatric-only population; single institution; single EEG hardware/protocol.

## Siena Scalp EEG Database (target / external validation domain)
- **Population:** 14 adult patients, Unit of Neurology and Neurophysiology, University of Siena.
- **Access:** Public, PhysioNet, no registration required.
- **Role in this project:** external validation ONLY. No Siena data, from any patient, is used in training, model selection, hyperparameter tuning, or the CORAL correction's target-statistics fitting is used only in the unsupervised (label-free) sense specified in H4 — Siena labels are used exclusively for post-hoc evaluation, never for fitting any trainable component.
- **Known limitations:** adult-only population; single institution; different EEG hardware/protocol than CHB-MIT — this is precisely the real, uncontrolled institutional shift the project studies, not a limitation to be corrected away.

## Ethics statement
Both datasets are public, previously de-identified, and released under their originating institutions' own approvals for secondary research use. This project does not seek, and does not require, new IRB approval for use of these datasets as-is. No new human subjects data is collected. (Check your own university's policy on whether a self-certification statement is required for secondary-data research even where a new full application is not — include one in the paper's ethics statement regardless.)

## What this project does NOT claim
- Generalization beyond epilepsy/seizure detection to other EEG tasks.
- Generalization beyond these two specific institutions to the broader space of possible hospitals/equipment.
- Clinical deployment readiness — see paper's Limitations section.
