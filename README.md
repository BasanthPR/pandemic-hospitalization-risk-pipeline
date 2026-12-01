# Pandemic Hospitalization Risk and Chest X-Ray Triage

This research project asks how to prioritize incoming public-health records and make the resulting decisions inspectable. The study follows two branches. One estimates hospitalization risk from CDC case-surveillance records. The other classifies chest X-rays and records a suggested triage action with an explanation. The branches have different inputs, labels, and evaluations.

The public checkout contains the tabular training scripts, Bloom-filter builders, saved artifacts, and streaming-output analysis. The journal article documents the larger Kafka–Spark, imaging, and reasoning prototype. Basanth Periyapatna Roopa Kumar is credited for formal analysis, resources, and original drafting. [Peer-reviewed article](https://doi.org/10.3390/a18120730) · [Portfolio write-up](https://basanthyajman.com/publication/pandemic-hospitalization-risk)

## Tabular pipeline

1. **Ingest and define the target.** The paper describes retrieving more than 3 million de-identified CDC COVID-19 Case Surveillance records through the Socrata API in 10,000-row pages and staging them as CSV. The scripts use `hosp_yn` as the target, keep known Yes/No outcomes, and require valid values for sex, age group, race/ethnicity, and medical-condition status.
2. **Balance and encode.** Randomly undersample the non-hospitalized class before a seeded 80/20 split. The baseline comparison one-hot encodes predictors. The tuning script selects four categorical inputs and fits a label encoder for each. Both scripts prepare encodings before splitting. For a new evaluation, fit preprocessing on training data and retain the natural prevalence in the holdout.
3. **Train and compare.** The public scripts compare logistic regression, random forest, and XGBoost. The paper also reports LightGBM and CatBoost. The XGBoost grid varies tree count and depth, learning rate, row subsampling, and column subsampling. It selects on three-fold F1 with log loss as the estimator evaluation metric. The paper reports mean CV F1 of 0.7609 with three folds and 0.7608 with five.
4. **Build a membership index.** The raw and label-encoded builders insert four-field signatures from known hospitalized cases into a Bloom filter using `pybloom-live`. Both configure a nominal 1% membership false-positive rate. This is a probabilistic lookup on a shared profile signature. Several patients can have the same signature. A membership hit is neither a unique patient identifier nor a hospitalization label.
5. **Replay and inspect.** The paper describes Kafka ingestion, Spark Streaming processing, and JSON decision output. Its controlled timing comparison scores both Bloom hits and misses with XGBoost. The public analysis scripts read line-delimited JSON output, parse the nested `value` payload, and count the predicted classes for the baseline, weighted, and synthetic runs. Prediction proportions are descriptive unless joined to ground truth.

The streaming prototype compared random sampling, sampling from empirical marginal distributions, and a Conditional Tabular GAN (CTGAN). The study evaluated the synthetic class distributions at 300, 500, and 1,000 epochs and selected 500 for the reported balance and stability. The public CTGAN analysis script reads a folder named for the 1,000-epoch experiment. It analyzes exported predictions and does not train the generator. [Methods and results, Sections 4.1 and 5.2–5.3](https://www.mdpi.com/1999-4893/18/12/730)

## Verified tabular results

The checked-in reports each cover 7,909 rows, including 3,909 labeled hospitalized and 4,000 labeled not hospitalized. The positive class was rare in the source population. The numbers below describe the balanced test set.

| Saved run | Accuracy | Hospital precision | Hospital recall | Hospital F1 |
| --- | ---: | ---: | ---: | ---: |
| [Logistic regression](logistic_regression_classification_report.txt) | 0.75 | 0.74 | 0.76 | 0.75 |
| [Random forest](random_forest_classification_report.txt) | 0.75 | 0.75 | 0.73 | 0.74 |
| [Untuned XGBoost](xgboost_classification_report.txt) | 0.75 | 0.75 | 0.73 | 0.74 |
| [Tuned XGBoost](xgb_tuned_classification_report.txt) | 0.75 | 0.72 | 0.80 | 0.76 |

The tuned model has 0.78 precision, 0.70 recall, and 0.73 F1 for the non-hospitalized class. Macro and weighted precision, recall, and F1 each round to 0.75 in that saved report. The repository also includes confusion matrices, ROC curves and AUC, feature importance, an accuracy chart, and a grid-search F1 heatmap. The baseline and tuned scripts use different feature preparation, so the table does not isolate the effect of tuning. [XGBoost ROC curve](xgboost_roc_curve.png) · [Model accuracy chart](model_accuracy_comparison.png) · [Grid search heatmap](xgb_gridsearch_heatmap.png)

In the paper's ten timing trials of 100,000 records apiece, Bloom plus XGBoost was faster in eight trials. The unweighted mean from Table 3 is **9.411 seconds with Bloom** and **9.498 seconds without**, or **0.92% lower mean runtime**. Several trials improved by roughly 3% to 6%, and two were slower. These timings measure the reported ablation workload. [Table 3](https://www.mdpi.com/1999-4893/18/12/730)

## Imaging and reasoning in the paper

The study combines public X-rays from The Cancer Imaging Archive and the COVID-19 Radiography Database. The combined raw pool contained 14,059 images. The paper reports a balanced 6,000-image development pool and a separate 433-image external set. It describes resizing to 224 × 224, normalization, augmentation, and undersampling. The model comparison uses Adam with batch size 32 and evaluates accuracy, class precision, recall, and F1 across epochs.

| Model | Best internal accuracy in Table 4 | Epoch | COVID-19 F1 | Normal F1 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 98.5% | 20 | 0.97 | 0.99 |
| MobileNetV2 | 99.1% | 20 | 0.98 | 0.99 |
| EfficientNet-B0 | 99.5% | 40 | 0.99 | 0.99 |

On the external set, Table 5 reports COVID-19 precision / recall / F1 of **1.00 / 0.97 / 0.98**, and Normal of **0.99 / 1.00 / 0.99**. The article gives **99.3%** overall accuracy, while Figure 14 shows 317 correctly classified Normal images, 112 correctly classified COVID-19 images, four false negatives, and zero false positives. That is **429 of 433 correct**, or **99.08%**. Both refer to the same reported external set. The image-level predictions would be needed to reconcile the difference. [Tables 4–5 and Figure 14](https://www.mdpi.com/1999-4893/18/12/730)

EfficientNet-B0 uses ImageNet transfer learning and a binary prediction head. Grad-CAM highlights image regions associated with a model prediction. The GPT-3.5-turbo prototype uses the predicted label, confidence, and a textual description of the heatmap to produce a reviewable decision record. The external run logged **317 LOG, 112 ALERT, and 4 FLAG** decisions, with mean classifier confidence of **0.998, 0.993, and 0.872**, respectively. The counts describe routing behavior. They do not measure agreement with clinician decisions or probability calibration. [Sections 4.2 and 5.5–5.6](https://www.mdpi.com/1999-4893/18/12/730)

## Stack, handoff, and reproduction

| Scope | Tools and entry points |
| --- | --- |
| Tabular profiling and modeling | Python, pandas, NumPy, scikit-learn, XGBoost, joblib, Matplotlib, seaborn. Start with [EDA](understanding_dataset.py), [baseline comparison](vairous_ml.py), and [grid search](hypertuning_xgb.py). |
| Membership index | `pybloom-live`, CSV, and pickle. See [raw Bloom builder](bloom_training.py) and [encoded Bloom builder](bloom_training_encoded.py). |
| Streaming-output analysis | JSONL and pandas. See [baseline](analyze_output.py), [weighted](analyze_output_weighted.py), and [CTGAN output](analyze_output_CTGAN.py). |
| Research prototype in the article | Apache Kafka, Spark Streaming, CTGAN, LightGBM, CatBoost, PyTorch, Torchvision, Apple MPS, Grad-CAM, and the OpenAI API. |

Use a compatible Python environment. Appendix B lists the original Python 3.10 and library versions. Place an authorized CDC export named `cdc_covid_data.csv` in a scratch working directory and run the training scripts from there. They write models, reports, and figures into the working directory. Run the grid search before the encoded Bloom builder if generating a matching encoder artifact. The scripts expect stream exports to contain the nested JSON string `value` and a top-level `prediction`. Only load pickle artifacts you trust.

A local smoke check built a Bloom artifact from synthetic rows and ran all three JSONL analysis scripts against synthetic batches. The study data snapshot, streaming producer and scorer, CTGAN training, and imaging and GPT implementation are outside this public checkout. Full replay requires those artifacts. An operational study would also need checks for data drift, subgroup errors, alert burden, latency under load, and performance on independent clinical data. The current results describe a research prototype.

## Citation

Pendyala, V. S., Kapadia, M., Periyapatnaroopakumar, B., Anandani, M., and Nagendran, N. (2025). *A Big Data Pipeline Approach for Predicting Real-Time Pandemic Hospitalization Risk*. Algorithms, 18(12), 730. [DOI 10.3390/a18120730](https://doi.org/10.3390/a18120730)
