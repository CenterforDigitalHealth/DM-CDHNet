# DM-CDHNet

DM-CDHNet is a generative transformer for longitudinal health records in type 2
diabetes. It reads a patient's history of diagnoses, prescriptions, and other
clinical records as a time-ordered sequence, and predicts what happens next:
when the next clinical event occurs, what it is, and, for medications, how the
prescription changes.

## Input representation

Each record is a token with the patient's age at that record. Medication tokens
also carry dose change (increase / maintain / decrease) and prescription
duration in days. Diagnoses, medication classes, laboratory and demographic
records, and death share one vocabulary. Laboratory and demographic records
serve as context only and are not prediction targets.

## Architecture

The backbone is a decoder-only transformer with:

- rotary position embeddings, grouped-query attention, and RMSNorm;
- alternating local and global causal attention;
- sparse mixture-of-experts (SwiGLU) feed-forward layers.

Prediction then follows a fixed order:

1. **Time** – distribution of the gap in days to the next clinical event.
2. **Event** – the next disease, medication class, or death, conditioned on that gap.
3. **Medication action** – first recorded, continuation, or restart of a medication class.
4. **Dose and duration** – whether the dose increases, and a mixture distribution
   over prescription duration, both conditioned on the class, action, and gap.

An auxiliary head estimates whether selected diseases will be recorded within
fixed future horizons.

## Prediction and generation

- **Single-step prediction** – event discrimination (AUC/AUPRC), dose and
  duration accuracy, and time error, with dose probabilities calibrated on
  validation data only.
- **Trajectory generation** – the model samples time, event, and medication
  attributes step by step to extend a patient's history over several years.
  Generated trajectories are compared with observed follow-up in event counts,
  medication patterns, and refill intervals.
- **Treatment simulation** – generation under alternative treatment scenarios,
  such as different medication choices or timing.

Evaluation follows an explicit reporting policy (`evaluation_policy.py`) that
filters targets for reporting without changing model inputs or inference.

## Code organization

| Component | Files | Purpose |
| --- | --- | --- |
| Model | `model.py`, `config.py`, `token_roles.py` | Architecture, configuration, and token definitions |
| Temporal modeling | `time_distributions.py` | Time-to-next-event distributions |
| Training | `train.py`, `train_model.py` | Training with fixed validation and resumable checkpoints |
| Evaluation | `evaluate.py`, `evaluate_auc.py`, `evaluation_policy.py`, `calibrate.py` | Next-event and window metrics, reporting policy, dose calibration |
| Generation | `inference.py`, `generate.py`, `generate_dynamic.py`, `generate_temporal.py`, `evaluate_generation.py` | Model loading, trajectory sampling, and generation evaluation |
| Simulation | `simulation/` | Batched cohort rollout and inference-time model adaptations |
| Workflow | `pipeline.py`, `utils.py` | Single entry point and shared utilities |

## Availability

This repository shares selected source code for research review and
methodological reference. Datasets, trained weights, and generated outputs are
not included, so the code cannot be run end to end from this repository alone.
