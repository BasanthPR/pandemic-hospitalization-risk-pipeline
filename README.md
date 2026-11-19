# Pandemic Hospitalization Risk

**Code for a peer-reviewed paper in *Algorithms* (MDPI), 2025.**

> Pendyala, V. S., Kapadia, M., Periyapatna Roopa Kumar, B., Anandani, M., Nagendran, N.
> *A Big Data Pipeline Approach for Predicting Real-Time Pandemic Hospitalization Risk.*
> Algorithms, 2025. [10.3390/a18120730](https://doi.org/10.3390/a18120730)

A dual pipeline for real-time pandemic triage: one branch predicts hospitalization risk from
streaming epidemiological records, the other classifies chest X-rays, and a reasoning layer turns
both into auditable triage comments.

Full write-up: **[basanthyajman.com/publication/pandemic-hospitalization-risk](https://basanthyajman.com/publication/pandemic-hospitalization-risk)**

## Results

| Metric | Value |
|---|---|
| XGBoost minority-class F1 | 0.76 |
| Chest X-ray classification accuracy | 99.5% |
| CDC records processed | 3M+ |

Minority-class F1 is the honest metric here. Hospitalization is the rare class, so overall accuracy
would have looked excellent while the model missed the cases that matter.

## Approach

- **Streaming risk branch** — XGBoost over 3M+ CDC COVID-19 records, with Bloom-filter
  pre-screening to drop duplicate and already-seen records before they reach the model.
- **Imaging branch** — EfficientNet-B0 for chest X-ray classification, with Grad-CAM so a clinician
  can see which region drove the prediction.
- **Reasoning layer** — a lightweight GPT-based step that converts model output into auditable
  ALERT / FLAG / LOG triage comments, rather than an unexplained score.
- **Load validation** — CTGAN generates synthetic records to test streaming robustness beyond the
  volume the real data could exercise.

## Repository layout

| Area | Files |
|---|---|
| Model training | `hypertuning_xgb.py`, `bloom_training.py`, `bloom_training_encoded.py` |
| Evaluation | `analyze_output.py`, `analyze_output_weighted.py`, `analyze_output_CTGAN.py` |
| Artifacts | `best_xgb_model.pkl`, `model.pkl`, `label_encoders.pkl` |
| Figures and reports | `*_classification_report.txt`, `*_confusion_matrix.png`, `*_roc_curve.png`, `model_accuracy_comparison.png` |

The three `analyze_output*` variants correspond to the unweighted, class-weighted and
CTGAN-augmented evaluation runs reported in the paper.

## Context

Research at San Jose State University, published in *Algorithms* (MDPI) in 2025. This is my one
peer-reviewed journal publication; the other research write-ups on my site are graduate projects.
