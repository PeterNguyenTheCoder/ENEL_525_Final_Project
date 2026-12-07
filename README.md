# Forecasting Monthly Calgary Transit Boardings (Bus and CTrain)

**ENEL 525 – Machine Learning for Engineers · University of Calgary · Fall 2026 · Course Project**
**Team:** Arpit Kaler (30172205), Peter Nguyen (30124193) · **Instructor:** Iqra Jawaid

One-step-ahead forecasts of next month's **bus** and **CTrain** boardings, using three neural networks built from scratch in NumPy (the course lab models) and compared against a seasonal naive baseline.

---

## 1. Problem and success criterion

| | |
|---|---|
| **Task** | Regression / one-step-ahead time-series forecasting, one model set per target (`Bus`, `CTrain`) |
| **Why it matters** | Boardings drive service planning, fleet and operator scheduling, and budgeting for Calgary Transit. |
| **Baseline** | Seasonal naive: predict each month as the same month last year, `a[n] = t[n-12]` |
| **Metrics** | MAE and MAPE (in riders), MASE (model MAE ÷ baseline MAE), MSE on the [0, 1]-scaled target (the quantity the networks minimise). Hyperparameters are chosen by **validation MAE**. |
| **Success criterion** | Best model's test MAE is at least **25% lower** than the baseline's (**MASE ≤ 0.75**) |

## 2. Models

| Model | Course lab | How it is trained |
|---|---|---|
| Seasonal naive (baseline) | – | Nothing to train |
| **Model 1** – Linear associator | Lab 2 | Pseudo-inverse rule `[W b] = T Z⁺`, with optional ridge term λ |
| **Model 2** – ADALINE | Lab 3 | Widrow-Hoff / LMS; learning rate set as a fraction of the Hessian stability limit `1/λmax(R)` |
| **Model 3** – Multilayer network | Lab 4 | Backpropagation, tansig hidden layer + linear output, early stopping on validation MSE |

All three are implemented directly with NumPy, with no ML library and no automatic differentiation.

## 3. Data

The notebook reads **one cleaned, merged monthly table**, `data/calgary_transit_dataset.csv` (222 rows, Jan 2007 – Jun 2025, 19 columns) and keeps only the pre-COVID months up to Feb 2020. It is built from five public sources:

| Data | Source | Used for |
|---|---|---|
| Transit ridership (bus and CTrain boardings) | [City of Calgary Open Data – Calgary Transit Ridership 2007–2025 (iema-jbc4)](https://data.calgary.ca/Transportation-Transit/Calgary-Transit-Ridership-2007-2025-/iema-jbc4) | **Targets** and lag inputs; baseline |
| Weather (daily, aggregated to monthly) | [Environment and Climate Change Canada – Historical Climate Data](https://climate.weather.gc.ca/historical_data/search_historic_data_e.html), Calgary Int'l A (station 2205, to Jul 2012) and Calgary Intl A (station 50430, Jul 2012 onward) | `weather` features (climate normals) |
| Gasoline price, Calgary | [Statistics Canada Table 18-10-0001-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000101) | `fuel` feature (previous month) |
| Unemployment rate, Calgary CMA (3-month moving average, seasonally adjusted) | [Statistics Canada Table 14-10-0459-01](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1410045901) | `employment` feature (previous month) |
| Transit service hours | [City of Calgary Open Data – Hours of service provided by Calgary Transit (64iy-rpqq)](https://data.calgary.ca/Transportation-Transit/Hours-of-service-provided-by-Calgary-Transit/64iy-rpqq) | `service` features |

### Files in the data folder

| File | Contents |
|---|---|
| `calgary_transit_dataset.csv` | **The only file the notebook loads.** Merged by month, one row per month |
| `calgary_transit_ridership.csv`, `gas_prices_calgary.csv`, `unemployment_calgary.csv`, `service_hours.csv`, `weather_calgary_monthly.csv` | The cleaned per-source tables that were merged into the file above |
| `Calgary_Transit_Ridership_2007_-_2025.csv`, `fuel.csv`, `unemployment.csv`, `Hours_of_service_provided_by_Calgary_Transit_20261118.csv`, `weather_calgary_daily.csv` | Raw downloads from the sources above, before cleaning |

> **Note on the two `weather_calgary_monthly.csv` files.** The raw-aggregated version has columns such as `mean_max_temp` and `days_with_temp` and contains blank values. The cleaned version used for the merge has `_c` / `_mm` / `_cm` unit suffixes and `days_with_data`. Keep the cleaned version in `data/`.

### Merged dataset columns

`date`, `ridership_total`, `boardings_total`, `bus_boardings`, `ctrain_boardings`, `mean_max_temp_c`, `mean_min_temp_c`, `mean_temp_c`, `heat_deg_days`, `cool_deg_days`, `total_rain_mm`, `total_snow_cm`, `total_precip_mm`, `mean_snow_on_grnd_cm`, `gas_price_cents_per_litre`, `unemployment_rate`, `bus_service_hours`, `ctrain_service_hours`, `total_service_hours`

### Missing values

| Column | Missing | Handling |
|---|---|---|
| `bus_boardings`, `ctrain_boardings`, `boardings_total` | Before Jan 2010 | Those months are never used as rows: the first complete row needs a full 12-month lag |
| `unemployment_rate` | Before Jan 2011 | Same: the first complete row is **Feb 2011** (lag-1 unemployment needs Jan 2011) |

No values are imputed. Rows with missing inputs are dropped.

## 4. Data split and leakage prevention

The split is **chronological, with no shuffling**.

| Set | Months | Used for |
|---|---|---|
| Training | Feb 2011 – Feb 2018 (85 months) | Fitting weights, scaling, climate normals |
| Validation | Mar 2018 – Feb 2019 (12 months) | Choosing hyperparameters; ablation study |
| **Test** | **Mar 2019 – Feb 2020 (12 months)** | **One final evaluation only (Section 9)** |

Leakage controls:

- The test months are marked immediately after loading (Section 3), and the exploratory analysis (Section 4) uses only months before Mar 2019.
- Min–max scalers are fit on the **fit set only**: training for tuning, training + validation for the final models.
- The `weather` features are **climate normals**, the average of each calendar month over *training years only*. Actual weather for the predicted month is never an input.
- `fuel` and `employment` use the **previous month's** value, because the current month's value is not yet published when forecasting.
- Lag features for a test month use actual previous months (true one-step-ahead forecasting); test *targets* are never used to fit anything.
- `service` hours use the current month's value, since Calgary Transit plans service in advance. This is the one input that is not strictly "before the month".

## 5. Features

Built by `make_features` (Section 5 of the notebook), grouped for the ablation study:

| Group | Features |
|---|---|
| `lags` | Boardings 1 … `n_lags` months ago, plus 12 months ago |
| `calendar` | Month as sin/cos, weekdays in the month, Stampede (July) flag, semester flag (Sep–Apr) |
| `weather` | Climate normals of mean temperature, snowfall, rain |
| `fuel` | Previous month's gas price |
| `employment` | Previous month's unemployment rate |
| `service` | This month's bus and CTrain service hours |

## 6. Results

All values below are from `results/test_results.csv` and `results/ablation_results.csv`.

### Hyperparameters chosen on the validation set

| Setting | Bus | CTrain |
|---|---|---|
| Lag window `n_lags` | 6 | 3 |
| Pseudo-inverse ridge λ | 0 | 0 |
| LMS learning rate | 0.0155 | 0.0190 |
| Backprop hidden neurons / learning rate | 3 / 0.05 | 3 / 0.05 |
| Backprop early-stopping iterations | 356 | 837 |

Search grids: `n_lags ∈ {1, 3, 6}` × `λ ∈ {0, 0.1, 1, 10, 30, 100}`; LMS rate = `{0.05, 0.1, 0.5, 0.9} × lr_max`; backprop `S¹ ∈ {3, 5, 10}` × `lr ∈ {0.01, 0.05}`, up to 2000 iterations. Everything is selected by validation MAE.

### Test set (Mar 2019 – Feb 2020)

| Target | Model | MAE (riders) | MAPE (%) | MASE | Meets goal (MASE ≤ 0.75) |
|---|---|---:|---:|---:|:---:|
| Bus | Seasonal naive | 116,175 | 1.93 | 1.000 | – |
| Bus | Pseudo-inverse | 154,524 | 2.57 | 1.330 | no |
| Bus | LMS | 228,105 | 3.84 | 1.963 | no |
| Bus | Backprop (10-seed average) | 218,174 | 3.68 | 1.878 | no |
| CTrain | Seasonal naive | 155,558 | 2.03 | 1.000 | – |
| CTrain | Pseudo-inverse | 164,855 | 2.10 | 1.060 | no |
| CTrain | **LMS** | **117,011** | **1.50** | **0.752** | no |
| CTrain | Backprop (10-seed average) | 168,873 | 2.21 | 1.086 | no |

**Uncertainty (backprop, 10 random seeds, single-run MAE, mean ± 1.96·s/√N):** Bus 230,863 ± 26,233 riders; CTrain 210,272 ± 15,810 riders. The table's backprop rows score the *average prediction* of the 10 networks, which is why they are lower than the single-run mean.

### Key findings

- **Bus: success criterion not met.** No network beat the seasonal naive baseline (all MASE > 1); pre-COVID bus ridership was stable, so "same month last year" was only about 2% off.
- **CTrain: success criterion just missed.** LMS beat the baseline by about 25% (MASE 0.752), just short of 0.75; the other networks did not beat it.
- **January and February 2020 are the worst months.** The City splits total boardings into bus and CTrain with a fixed share, and that share changed in Jan 2020, which no input can anticipate.
- **Ablation (pseudo-inverse, validation MAE increase when a group is removed):**

| Removed group | Bus | CTrain |
|---|---:|---:|
| lags | +81.2% | +127.3% |
| weather | +69.5% | +16.0% |
| calendar | +47.9% | +12.5% |
| employment | +33.3% | −20.5% |
| service | +14.4% | −19.0% |
| fuel | −5.2% | +4.1% |

  Both rely most on recent history. Bus also relies on weather, calendar and employment. Because the weather inputs are calendar-month averages, they act as extra seasonal information, not evidence that day-to-day weather drives ridership. Removing the employment and service features slightly *improves* CTrain.

## 7. Repository layout

```
.
├── ENEL525_Project.ipynb        # the whole project: data → features → tuning → test → analysis
├── README.md
├── data/                        # you create this: see "Getting the data" below
│   └── calgary_transit_dataset.csv   (+ the other source CSVs listed in Section 3)
├── tuned_results/               # created by Section 8: Bus.json, CTrain.json
└── results/                     # created by Section 10e: test_results.csv, ablation_results.csv
```

## 8. Setup and reproduction (VS Code)
 
**Requirements:** [Visual Studio Code](https://code.visualstudio.com/), Python 3.9+, and the VS Code **Python** and **Jupyter** extensions (both from Microsoft). The packages are listed in `requirements.txt` (NumPy, pandas, Matplotlib, Jupyter). No GPU is needed.
 
1. **Get the project.** Clone the repository (or download and unzip it), then in VS Code choose **File → Open Folder…** and open the project's root folder, the one that contains `ENEL525_Project.ipynb`. The notebook uses relative paths (`data/`, `tuned_results/`, `results/`), so the root folder must be the one VS Code has open.
2. **Create a clean environment.** Open the integrated terminal (**Terminal → New Terminal**) and run:
```bash
python -m venv .venv
```
 
   Activate it (VS Code usually does this automatically in new terminals once the interpreter is selected in step 3):
 
```bash
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```
 
3. **Select the interpreter.** Press `Ctrl+Shift+P` (`Cmd+Shift+P` on macOS), run **Python: Select Interpreter**, and choose the one inside `.venv`.
4. **Install the dependencies** in the same terminal:
```bash
pip install -r requirements.txt
```
 
5. **Open the notebook.** Click `ENEL525_Project.ipynb` in the Explorer. In the top-right corner of the notebook, click **Select Kernel → Python Environments…** and choose the `.venv` environment.
6. **Run it.** Follow "Running the notebook" below. Use `Shift+Enter` to run a cell and move to the next, or the **Run All** button for sections that have no manual step.
### Getting the data
 
1. The repository already includes `data/calgary_transit_dataset.csv`, which is all the notebook needs. (The path is set by `DATA_DIR` in Section 1, and the default `"data/"` works when the project root folder is open in VS Code.)
2. To rebuild that file from scratch, download the five sources linked in Section 3. ECCC has no monthly table for the current airport station, so download **daily** weather year by year from each station's page, then aggregate to months. Merge on the first-of-month `date`.
### Running the notebook
 
Run the cells **in order**. Section 8 is run **once per target**:
 
1. Run Sections 1–7 once.
2. Set `TARGET_NAME = "Bus"` (Section 8) and run Sections 8a–8d and the save cell. This writes `tuned_results/Bus.json`.
3. Set `TARGET_NAME = "CTrain"` and run Sections 8a–8d and the save cell again. This writes `tuned_results/CTrain.json`.
4. Run Section 9 **once**. It loads both JSON files, retrains on training + validation, and predicts the test year. Do not change any settings based on its output.
5. Run Section 10 for the plots, residual table, ablation study, and the saved CSVs in `results/`.
Section 8d (backprop, pure-NumPy loops over every month) is the slowest cell. The tuned settings for both targets are already saved in `tuned_results/` (`Bus.json`, `CTrain.json`), so you can skip Section 8 and go straight to Section 9. Re-running Section 8 overwrites them.
 
### Reproducibility and random seeds
 
| Where | Seed |
|---|---|
| Global NumPy seed | `SEED = 525` |
| Backprop tuning (Section 8d) | `seed = 525` |
| Final backprop (Section 9) | seeds `0 … 9` (`N_RUNS = 10`) |
| LMS and pseudo-inverse | Deterministic: LMS starts from zero weights |

## 9. Limitations and future work

- **Small data:** 85 monthly rows for training, and a 12-month test set means any single unusual month (such as Jan 2020) moves the metrics a lot.
- **Pre-COVID only:** the models are trained and tested on months up to Feb 2020; they may not generalise to the COVID and post-COVID period.
- **Climate normals, not forecasts:** the models cannot react to unusual weather. Real weather forecasts would be a natural extension.
- **Seasonal naive is a strong baseline on stable series:** it was not beaten for bus.
- **One-step-ahead only:** multi-month horizons would need recursive or direct forecasting.
- **Future work:** extend the models to the COVID and recovery years after Feb 2020, add holiday and event calendars, try rolling-origin cross-validation for tighter uncertainty estimates, and compare against a library baseline (e.g., a tuned ARIMA or gradient boosting).

**Ethics:** all data are public, aggregate monthly counts, with no personal or rider-level information. Forecast errors could affect service decisions, so predictions should support planners, not replace them, and should be monitored for drift.

## 10. AI tool use

- AI was used to generate a template of the project as a starting point for designing the 3 ML models. AI was also used to draft the Readme file

## 11. Contributions

- Arpit: Created Project Template and designed the 3 ML models and compiled the program
- Peter: Sourced the data needed for this project, tested the models and created the Readme file

## 12. Acknowledgements and references

- Course labs 2–4 (pseudo-inverse rule, Widrow-Hoff/LMS, backpropagation), ENEL 525, University of Calgary; Hagan, Demuth, Beale & De Jesús, *Neural Network Design*.
- City of Calgary Open Data (ridership and service hours); Environment and Climate Change Canada (weather); Statistics Canada (gasoline prices, labour force).
