# Industrial IoT Sensor Fault Detection

An end-to-end machine learning pipeline that detects machine faults from industrial IoT (IIoT)
sensor data. The project benchmarks five different models — spanning classical machine learning
and deep learning — while carefully preventing the data leakage that is common in
time-series sensor datasets.

## Project Overview

The dataset contains readings from 52 sensors sampled every minute, with a `machine_status`
label indicating whether the pump is operating normally or is in a faulty state. The goal is to
predict faults reliably despite two major challenges:

1. **Temporal autocorrelation** — Consecutive minutes have nearly identical sensor values.
   A naive `train_test_split(shuffle=True)` leaks a near-copy of every test minute into the
   training set, producing a misleading 100% accuracy.
2. **Temporal clustering of faults** — The faulty episodes are concentrated in the first 75% of
   the timeline, so a plain chronological split can leave zero faulty samples in the test set.

**Solution: Group-Aware Temporal Split.** The data is divided into fixed 4-hour time blocks that
are treated as groups, and `GroupShuffleSplit` keeps every minute from the same block entirely in
either the train or the test set. This prevents temporal leakage while still guaranteeing faulty
samples on both sides of the split.

## Models

| Model | Type | Notes |
|---|---|---|
| Random Forest | Classical ML | Tree-based ensemble, interpretable via feature importance and SHAP |
| SVM | Classical ML | RBF-kernel classifier (subsampled due to O(N^2) complexity) |
| MLP | Classical ML | Fully connected neural network |
| CNN-LSTM | Deep Learning | Convolutional + recurrent architecture for temporal patterns |
| Transformer | Deep Learning | Attention-based sequence model |

Two pipelines are used:

- **Pipeline A (Classical ML):** flat feature rows with block IDs, `GroupShuffleSplit`, and SMOTE
  to address class imbalance.
- **Pipeline B (Deep Learning):** chronological sliding windows built over the time series.

## Methodology Highlights

- Exploratory data analysis of all 52 sensors.
- Explicit data-leakage check, including removal of target-proxy sensors that are almost perfectly
  correlated with the label.
- Handling of extreme class imbalance (roughly 93% normal vs. 7% faulty) with SMOTE and a focus on
  Recall and F1-Score rather than raw accuracy.
- Hyperparameter tuning for every model.
- Explainable AI with SHAP analysis on the Random Forest model.
- Comparative evaluation across Accuracy, Precision, Recall, F1-Score, AUC-ROC, training time, and
  inference time, plus 5-fold cross-validation for confidence intervals.

## Dataset

The dataset (`sensor.csv`, ~120 MB, 220,000+ rows, 52 sensors) is **not** included in this
repository because it exceeds GitHub's file-size limit.

Download it from Kaggle and place `sensor.csv` in the project root, next to the notebook:

- Kaggle: [Pump Sensor Data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)

The notebook loads it directly with:

```python
df = pd.read_csv('sensor.csv')
```

## Setup

```bash
# 1. (Optional) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download sensor.csv from Kaggle (see Dataset section) into the project root

# 4. Launch the notebook
jupyter notebook Fault_Detection_IIoT.ipynb
```

Running the notebook regenerates the plots as `.png` files and writes `model_results.csv`
to the project root. These are build artifacts (the plots are already embedded in the notebook
output) and are excluded via `.gitignore`.

One optional cell draws the CNN-LSTM architecture diagram with `plot_model`, which needs the
[Graphviz](https://graphviz.org/download/) system binary in addition to the `pydot` package. If
Graphviz is not installed, that cell is skipped gracefully and the rest of the notebook runs fine.

## Repository Structure

```
.
├── Fault_Detection_IIoT.ipynb   # Full analysis, training, and evaluation
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

## Results

All five models are benchmarked on the same dataset with a consistent set of metrics. Because of
the strong class imbalance, F1-Score, Recall, and AUC-ROC are treated as the primary metrics.
Training and inference times are also measured to assess real-time deployment feasibility, where
Random Forest stands out as fast and interpretable, and the deep learning models are evaluated for
their ability to capture temporal patterns. See the notebook for the full quantitative tables,
confusion matrices, and plots.
