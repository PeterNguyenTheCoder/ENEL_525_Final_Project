# Forecasting Monthly Calgary Transit Boardings (Bus and CTrain)

**ENEL 525 – Machine Learning for Engineers · University of Calgary · Fall 2026 · Course Project**
**Team:** Arpit Kaler (30172205), Peter Nguyen (30124193) · **Instructor:** Iqra Jawaid

One-step-ahead forecasts of next month's **bus** and **CTrain** boardings, using three neural networks built from scratch in NumPy (the course lab models) and compared against a seasonal naive baseline.

---

## 1. Models

| Model | Course lab | How it is trained |
|---|---|---|
| Seasonal naive (baseline) | – | Nothing to train |
| **Model 1** – Linear associator | Lab 2 | Pseudo-inverse rule `[W b] = T Z⁺`, with optional ridge term λ |
| **Model 2** – ADALINE | Lab 3 | Widrow-Hoff / LMS; learning rate set as a fraction of the Hessian stability limit `1/λmax(R)` |
| **Model 3** – Multilayer network | Lab 4 | Backpropagation, tansig hidden layer + linear output, early stopping on validation MSE |

All three are implemented directly with NumPy, with no ML library and no automatic differentiation.

## 2. Data

The notebook reads **one cleaned, merged monthly table**, `data/calgary_transit_dataset.csv` (Jan 2007 – Jun 2025), and keeps only the pre-COVID months up to Feb 2020. It is built from five public sources:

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

**Split (chronological, no shuffling):** training Feb 2011 – Feb 2018, validation Mar 2018 – Feb 2019, test Mar 2019 – Feb 2020.

## 3. Repository layout

```
.
├── ENEL525_Project.ipynb        # the whole project: data → features → tuning → test → analysis
├── README.md
├── data/                        # you create this: see "Getting the data" below
│   └── calgary_transit_dataset.csv   (+ the other source CSVs listed in Section 2)
├── tuned_results/               # created by Section 8: Bus.json, CTrain.json
└── results/                     # created by Section 10e: test_results.csv, ablation_results.csv
```

## 4. Setup and reproduction (VS Code)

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
2. To rebuild that file from scratch, download the five sources linked in Section 2. ECCC has no monthly table for the current airport station, so download **daily** weather year by year from each station's page, then aggregate to months. Merge on the first-of-month `date`.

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

## 5. Results

Test results and the ablation study are saved in `results/` (`test_results.csv`, `ablation_results.csv`) and discussed in the report.

## 6. AI tool use

- AI was used to generate a template of the project as a starting point for designing the 3 ML models. AI was also used to draft the Readme file

## 7. References

- Course labs 2–4 (pseudo-inverse rule, Widrow-Hoff/LMS, backpropagation), ENEL 525, University of Calgary; Hagan, Demuth, Beale & De Jesús, *Neural Network Design*.
- City of Calgary Open Data (ridership and service hours); Environment and Climate Change Canada (weather); Statistics Canada (gasoline prices, labour force).
