# Synthetic Glucose Time Series

Evelyn Vo and Chris Medina · MSCS 435/635 Advanced Machine Learning · University of Wisconsin–Stout

> **Headline:** On 7 held-out participants, a compact probabilistic GRU had an **80.4% lower test Wasserstein-1 distance** than a pooled AR(12) (**0.1055** vs. **0.5384** mg/dL) when generating next-hour CGM glucose trajectories.

| Same real history, three simulated futures per model | Signed 5-minute glucose changes (test set) |
|:---:|:---:|
| ![Test history with three simulated next-hour futures from the pooled AR(12) and the probabilistic GRU](test_results/test_ar_vs_gru.png) | ![ECDF of observed vs. simulated five-minute glucose changes on the test set](test_results/test_glucose_change_ecdf.png) |

📊 Slides: [AML Project 2 Slides](docs/AML-Project-2-Slides.pptx)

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

| GRU pipeline | AR pipeline |
|:---:|:---:|
| ![GRU pipeline: load CGM data, clean, split and window, train GRU, generate next hour, compare to real people](images/gru.png) | ![AR pipeline: load CGM data, clean, split and window, fit AR, generate next hour, compare to real people](images/ar.png) |

## Run the evaluation

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/ChrisMedkit/Synthetic-Glucose-Time-Series.git
cd Synthetic-Glucose-Time-Series
python -m pip install -r requirements.txt
```

Versions in `requirements.txt` are the ones we tested with (Python 3.14).

### 2. Prepare the dataset

Download and extract [CGMacros v1.0.0](https://physionet.org/content/cgmacros/1.0.0/). In `Data Pipelines/baseline.py`, set `DATA` to the path of your extracted `CGMacros` folder if it differs from the default (`~/Datasets/cgm/cgmacros/CGMacros`). Then run:

```bash
python "Data Pipelines/baseline.py" --save
```

The script saves `cgmacros_windows.npz` in the parent folder of `DATA`. The dataset and generated `.npz` files are not committed (see `.gitignore`).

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

## Meal features (winter break extension, in progress)

`Data Pipelines/meal.py` reuses the baseline cleaning and participant split and cuts a **1-hour-before / 1-hour-after window around every logged meal** (`X: (N, 24)` mg/dL; the history ends at the last reading before the meal). Each window comes with its meal row (`meta`): `meal_type` (breakfast / lunch / dinner / snack), recorded CSV macros (`csv_calories`, `csv_carbs`, `csv_protein`, `csv_fat`, `csv_fiber`), the cleaned eaten fraction, and the eaten macros `net_carbs`, `net_protein`, `net_fat`, `net_fiber`. Macros come from the CSV by default; `load_data(macro_source="gemini")` or `"hybrid"` uses Gemini estimates from the meal photos instead (needs a local, uncommitted `geminicache.jsonl`, filled with `python "Data Pipelines/meal.py" --extract-gemini` and a `GEMINI_API_KEY`).

```python
from meal import load_data            # run from "Data Pipelines/" or add it to sys.path
data = load_data()                    # everything baseline.load_data() gives, plus:
X, meta = data["val_meals"]           # also train_meals / test_meals
meta[["net_carbs", "net_fiber", "net_protein", "net_fat", "meal_type"]]
```

`python "Data Pipelines/meal.py"` runs its self-checks (1,272 / 129 / 239 gap-free meal windows for train / val / test, no participant leaks).

**Post-meal spike metrics** (`meal_metrics.py`, unit-tested in `tests/`): peak, delta peak (peak − glucose at meal start), time-to-peak, incremental AUC above the meal-start reading, end delta, return-to-baseline flag, and recovery slope. They work on observed windows `(N, T)` and on simulated paths `(N, n_paths, T)`.

**Meal-conditioned GRU** (`MealGRU.py`): starts from `gru.pt` and adds a head that sees the GRU state, minutes since the meal, and meal features (log net carbs / fiber / protein / fat, meal type, time of day). It is fine-tuned on the training participants' meal windows with early stopping on validation meals. An ablation, *Meal-timing GRU*, gets the same fine-tuning but only knows that a meal happened at t = 0.

```bash
python MealGRU.py                  # fine-tune both variants, saves meal_gru.pt (~20 s on CPU)
python meal_eval.py --split val    # model selection
python meal_eval.py --split test   # held-out participants
python -m pytest tests             # spike-metric unit tests
```

Held-out test meals (239 meals, 7 participants, 30 paths per meal; full table in [`meal_results/test_meal_results.txt`](meal_results/test_meal_results.txt)). Wasserstein-1 (W1) compares observed and simulated distributions; MAE compares each meal's median simulated value with what was observed.

| Model | W1 5-min changes (mg/dL) | W1 delta peak (mg/dL) | W1 time-to-peak (min) | W1 iAUC | MAE delta peak (mg/dL) |
|---|---:|---:|---:|---:|---:|
| GRU (unconditional) | 2.882 | 32.3 | 13.2 | 814 | 40.2 |
| Meal-timing GRU | 1.191 | 11.6 | 4.1 | 276 | 30.3 |
| **MealGRU** | **0.805** | **7.1** | **2.7** | **157** | **28.4** |

![Observed vs. simulated post-meal glucose change by net-carb tier on the test set](images/meal_test_trajectories_by_carb_tier.png)

![ECDFs of observed vs. simulated delta peak, time-to-peak and iAUC on the test set](images/meal_test_spike_metrics.png)

After meals, the unconditional GRU barely rises. Fine-tuning on meal windows does most of the work, and the meal features reduce post-meal W1 further (1.19 → 0.80 mg/dL). The carb response is still too flat: for high-carb meals (≥ 66 g) the MealGRU's mean delta peak is 41 mg/dL vs. 60 observed. Simulated rises also start right at t = 0, while observed glucose starts rising about 15–20 minutes after the logged meal time.

## Limitations & future work

- **Small cohort:** 45 adults with about 10 days each, Dexcom G6 Pro only, none on insulin. The test set has only 7 participants (multiple windows per person), and we have not run formal significance tests.
- **Warm start, one hour:** every generated hour starts from a real 1-hour history. We do not generate full days.
- **Privacy not audited:** synthetic traces are not private by default, especially outlier spikes.
- **Cleaned data:** readings are clipped to 40–400 mg/dL and jumps over 40 mg/dL are removed.
- **Meal work in progress:** the 1-hour post-meal window cuts off many peaks (glucose is still rising at 60 min in about 30% of training meals), so next steps are 2-hour post-meal windows, stronger carb conditioning (absorption-curve features, a learned meal-timing delay), per-person baselines, and comparing CSV vs. Gemini photo macros.

## Project files

| File | Purpose |
|---|---|
| `Data Pipelines/baseline.py` | Cleans the Dexcom readings, splits participants, and saves the forecast windows. |
| `Data Pipelines/meal.py` | Adds 1h pre/post-meal glucose windows with recorded (or Gemini photo-estimated) meal macros for each split. |
| `AR.py` | Fits the pooled AR and generates trajectories by sampling training residuals. |
| `GRU.py` | Defines the GRU and provides functions for training and simulation. |
| `gru.pt` | Saved GRU model weights used for evaluation. |
| `val.py` | Compares both models on the validation set. |
| `Test.py` | Evaluates both models on the held-out test set and generates the test figures. |
| `meal_metrics.py` | Post-meal spike metrics (peak, delta peak, time-to-peak, iAUC, return to baseline). |
| `MealGRU.py` / `meal_gru.pt` | Meal-conditioned GRU (and meal-timing ablation), fine-tuned from `gru.pt`. |
| `meal_eval.py` | Compares GRU, Meal-timing GRU, and MealGRU after meals and draws the meal figures. |
| `tests/` | Unit tests for the spike metrics. |
| `docs/` | Project presentation slides. |

## License and data citation

Code is released under the [MIT License](LICENSE). The CGMacros data is **not** included and is licensed separately by PhysioNet (CC BY-NC-SA 4.0).

Gutierrez-Osuna, R., Kerr, D., Mortazavi, B., & Das, A. (2025). *CGMacros: a scientific dataset for personalized nutrition and diet monitoring* (Version 1.0.0). PhysioNet. [https://doi.org/10.13026/3z8q-x658](https://doi.org/10.13026/3z8q-x658)
