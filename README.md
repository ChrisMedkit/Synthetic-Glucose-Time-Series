# Synthetic Glucose Time Series

Evelyn Vo and Chris Medina

## Project overview

Given 12 observed glucose readings, can a probabilistic GRU generate next-hour trajectories whose five-minute glucose changes more closely match observed changes than a pooled linear autoregressive model?

We compare both approaches using Dexcom G6 Pro readings from CGMacros. Each model receives the same 12 observed readings and generates 30 possible next-hour trajectories, each containing 12 simulated readings.

## Data and methods

We split the 45 participants into 35 for training, 3 for validation, and 7 for testing, stratified by diabetes group. Each participant appears in only one split.

| Model | How it generates the next reading |
|---|---|
| Pooled AR(12) | Predicts the next glucose level from the 12 most recent readings and adds a sampled training residual. |
| Probabilistic GRU | Uses recent glucose levels and changes to estimate probabilities for the next five-minute change, then samples a change and adds it to the latest reading. |

Both models feed each simulated reading back into the history and repeat for 12 steps. The GRU standardizes its input history using statistics from the training participants.

## Run the evaluation

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/ChrisMedkit/Synthetic-Glucose-Time-Series.git
cd Synthetic-Glucose-Time-Series
python -m pip install numpy pandas scikit-learn scipy matplotlib torch
```

### 2. Prepare the dataset

Download and extract [CGMacros v1.0.0](https://physionet.org/content/cgmacros/1.0.0/). In `Data Pipelines/baseline.py`, set `DATA` to the path of your extracted `CGMacros` folder if it differs from the default. Then run:

```bash
python "Data Pipelines/baseline.py" --save
```

The script saves `cgmacros_windows.npz` in the parent folder of `DATA`.

### 3. Run validation and testing

Keep `gru.pt` in the same folder as `GRU.py`. The evaluation scripts load the saved GRU checkpoint and fit the AR using the training windows. Replace `path/to/cgmacros_windows.npz` with the path to your generated file.

```bash
python val.py "path/to/cgmacros_windows.npz" --n-paths 30 --seed 42
python Test.py "path/to/cgmacros_windows.npz" --n-paths 30 --seed 42
```

`val.py` saves `validation_ar_vs_gru.png`. `Test.py` saves `test_ar_vs_gru.png` and `test_glucose_change_ecdf.png` in the directory where you run the commands.

## Results

Our primary metric was Wasserstein-1 distance between the observed and simulated distributions of signed five-minute glucose changes. Lower values indicate a closer match. On 698 validation windows, the AR scored **0.4790 mg/dL** and the GRU scored **0.1917 mg/dL**.

| Metric on 1,636 held-out test windows | Observed | Pooled AR(12) | Probabilistic GRU |
|---|---:|---:|---:|
| Wasserstein-1 distance (mg/dL) | — | 0.5384 | **0.1055** |
| Five-minute changes greater than 15 mg/dL in magnitude | 1.83% | 1.54% | 1.63% |
| Lag-1 correlation of five-minute changes | 0.605 | 0.590 | 0.600 |

The GRU had an **80.4% lower test Wasserstein-1 distance** than the pooled AR. Both models generated large changes less often than observed. These results describe performance on this split of seven held-out participants.

## Project files

| File | Purpose |
|---|---|
| `Data Pipelines/baseline.py` | Cleans the Dexcom readings, splits participants, and saves the forecast windows. |
| `AR.py` | Fits the pooled AR and generates trajectories by sampling training residuals. |
| `GRU.py` | Defines the GRU and provides functions for training and simulation. |
| `gru.pt` | Saved GRU model weights used for evaluation. |
| `val.py` | Compares both models on the validation set. |
| `Test.py` | Evaluates both models on the held-out test set and generates the test figures. |

## Data citation

Gutierrez-Osuna, R., Kerr, D., Mortazavi, B., & Das, A. (2025). *CGMacros: a scientific dataset for personalized nutrition and diet monitoring* (Version 1.0.0). PhysioNet. [https://doi.org/10.13026/3z8q-x658](https://doi.org/10.13026/3z8q-x658)