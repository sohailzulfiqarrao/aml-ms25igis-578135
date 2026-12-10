# Applied Machine Learning Assignment 3 – Predicting Above-Ground Biomass with Support Vector Regression: Report

| | |
|---|---|
| **Name** | Sohail Zulfiqar |
| **Registration ID** | 578135 |
| **Email** | szulfiqar.ms25igis@student.nust.edu.pk |
| **Program** | MS GIS & RS – 2025 |
| **Subject** | Applied Machine Learning (Dr Hammad Gilani) |
| **Repository** | https://github.com/sohailzulfiqarrao/aml-ms25igis-578135 (folder `Assignments/Assignment 3`) |
| **Live page** | https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/Assignments/Assignment%203/ |
| **Notebook** | [`SVR_AGB_Assignment.ipynb`](SVR_AGB_Assignment.ipynb), data in [`SVM_Regression.xlsx`](SVM_Regression.xlsx) |

## 1. Objective and data

The aim is to predict plot-level above-ground biomass (`AGB`, Mg/ha) from terrain and location, using support vector regression (SVR). `SVM_Regression.xlsx` has **150 forest plots** and four candidate predictors:

| Variable | Meaning |
|---|---|
| `Plot_ID` | Field plot number (identifier, not a predictor) |
| `Longitude`, `Latitude` | Plot centre, decimal degrees |
| `Elevation_m` | Elevation, m (443 to 3520) |
| `Aspect_deg` | Slope aspect, degrees clockwise from north |
| `AGB` | Target: above-ground biomass, Mg/ha (7.8 to 828.2) |

## 2. Method

1. **Completeness audit.** All 150 rows are complete: 0 nulls, no sentinel values and no duplicate locations.
2. **Log target.** AGB is right-skewed (skewness 2.20; median 101.6, mean 151.0, 8 plots beyond the upper IQR fence). The high values are real measurements, so they are kept. The model is fitted on ln(AGB) (skewness −0.33) and predictions are transformed back to Mg/ha. On the log scale SVR's single tube width means a fixed percentage error.
3. **Circular aspect.** Aspect is replaced by northness = cos(aspect) and eastness = sin(aspect), so that 1° and 359° sit next to each other. The model uses five features.
4. **Split and scaling.** An 80/20 split with seed 42 gives 120 training plots and 30 test plots. A `StandardScaler` is the first step of the pipeline, so it is fitted on each fold's training rows only.
5. **Hyperparameter search.** `GridSearchCV` with 5-fold CV over 128 configurations (640 fits): linear, polynomial (degree 2, 3) and RBF kernels, C from 0.01 to 100, ε from 0.05 to 0.5 (ln units) and γ from 0.01 to 3.
6. **Evaluate.** Test-set scores against the training mean and median, 5-fold CV of the selected model, 5-fold CV repeated 10 times for every kernel, a mean-only `DummyRegressor` and linear regression, and a 200-shuffle permutation test.

## 3. Results

### Kernel search (5-fold CV on the 120 training plots)

| Kernel | Best C | Best ε | Best γ / degree | CV R² |
|---|---|---|---|---|
| **RBF (selected)** | 0.1 | 0.5 | γ = 1 | **−0.053** |
| Polynomial | 1 | 0.05 | degree 2 | −0.059 |
| Linear | 0.01 | 0.5 | – | −0.072 |

The selected model keeps 66 of the 120 training plots (55%) as support vectors.

### Train and test scores

| Partition | MAE | RMSE | R² | R² (ln scale) | MAPE % |
|---|---|---|---|---|---|
| SVR, training (120 plots) | 79.28 | 124.73 | 0.050 | 0.121 | 92.3 |
| **SVR, testing (30 plots)** | 112.21 | 177.31 | **−0.084** | 0.084 | 130.1 |
| Training mean, on test | 117.08 | 173.17 | −0.034 | −0.067 | 177.3 |
| Training median, on test | 119.12 | 186.04 | −0.194 | −0.006 | 125.6 |

MAE and RMSE are in Mg/ha.

### 5-fold cross-validation of the selected SVR

| Fold | R² | RMSE (Mg/ha) |
|---|---|---|
| 1 | −0.0842 | 177.31 |
| 2 | −0.1668 | 139.34 |
| 3 | −0.0007 | 122.00 |
| 4 | 0.0165 | 151.28 |
| 5 | −0.0446 | 102.24 |
| **Mean (± std)** | **−0.0560 (±0.0656)** | **138.43 (±25.52)** |

### All models, 5-fold CV repeated 10 times (50 scores each)

| Model | Mean R² | Std | RMSE (Mg/ha) |
|---|---|---|---|
| Predict the mean (`DummyRegressor`) | −0.045 | 0.102 | 136.0 |
| **SVR, RBF** | **−0.049** | 0.083 | 137.3 |
| SVR, polynomial | −0.058 | 0.131 | 137.4 |
| SVR, linear | −0.084 | 0.085 | 139.3 |
| Linear regression on ln AGB | −0.136 | 0.115 | 142.5 |

### Permutation test

With AGB shuffled 200 times, only 6 runs scored as well as the real data (real CV R² −0.056, shuffled mean −0.094), so p = 7/201 = 0.035.

## 4. Figures

### AGB distribution and plot locations
![AGB on the raw and log scales, and the plot locations coloured by ln AGB](images/agb-distribution.png)

The raw target has a long right tail; the log scale is close to symmetric. High and low biomass plots sit side by side across the study area.

### Correlation matrix
![Correlation matrix of the five predictors, raw aspect, AGB and ln AGB](images/correlation-matrix.png)

No predictor correlates with AGB beyond |r| = 0.14 on either scale (strongest: northness with ln AGB, r = −0.13).

### Hyperparameter grid
![Heat map of RBF-SVR cross-validated R² across C and gamma](images/hyperparameter-heatmap.png)

Every cell is negative. The scores collapse as C and γ grow together, down to R² = −3.04 at C = 100, γ = 0.5: a flexible model fits noise in the training folds.

### The ε-tube on one predictor
![Three panels of a one-predictor RBF-SVR on elevation, showing the tube and the support vectors](images/svr-epsilon-tube.png)

A teaching view with elevation alone. Points inside the tube cost nothing; the circled support vectors define the fit. C = 0.1 is nearly flat, C = 1 bends gently, C = 100 with γ = 30 chases single plots.

### Model comparison and permutation test
![Box plots of repeated CV R² for each model, beside the permutation test histogram](images/model-comparison.png)

Every model's CV R² is centred below zero; the RBF-SVR ties with predicting the mean. The real-data score sits in the upper tail of the shuffled scores.

### Observed against predicted, and residuals
![Observed against predicted AGB on the test plots, and the residual histogram](images/model-evaluation.png)

Predictions on the test plots span only 90.4 to 135.2 Mg/ha while observations span 12.4 to 716.8 Mg/ha, so the points form a flat band. The two densest plots (686.6 and 716.8 Mg/ha) are under-predicted by 576 and 594 Mg/ha.

## 5. Diagnostics and limits

- **No predictive skill.** Test R² is −0.084 and the CV mean −0.056: the model does not predict unseen plots better than the training mean. The permutation test (p = 0.035) shows a faint signal, too weak to be useful.
- **The search confirms it.** It picked the smallest C and the widest tube offered for the RBF and linear kernels: with nothing to follow, the best model stays nearly flat.
- **Back-transformation bias.** A model fitted on ln(AGB) and transformed back with exp predicts close to the geometric mean, which is below the arithmetic mean for a right-skewed target. A smearing correction would raise all predictions; it would not change their ranking.
- **The predictors are the limit, not the method.** Biomass depends on stand structure, forest type and disturbance. Optical indices (NDVI, EVI, red-edge), SAR backscatter (Sentinel-1, ALOS PALSAR), lidar canopy height (GEDI, ICESat-2), slope and forest type are the variables that would give the SVR something to learn.
- **Small sample.** With 30 test plots the test R² is noisy; the repeated CV over 50 splits is the steadier comparison.

## 6. Files and how to run

| File | What it is |
|---|---|
| `SVR_AGB_Assignment.ipynb` | The notebook: audit, log target, circular aspect, kernel grid search, baselines, permutation test and diagnostics |
| `SVM_Regression.xlsx` | Its input data |
| `index.html`, `images/` | The results page and the six figures written by the notebook |

The notebook asks for the data file each time it runs. In [Google Colab](https://colab.research.google.com/github/sohailzulfiqarrao/aml-ms25igis-578135/blob/main/Assignments/Assignment%203/SVR_AGB_Assignment.ipynb) a Choose Files button appears under the cell; in Jupyter on your own computer a file dialog opens, which may sit behind the browser. Choose `SVM_Regression.xlsx`, or a CSV with the same columns. Cancelling the dialog uses `SVM_Regression.xlsx` from the working folder. To run it locally, from this folder:

```
pip install notebook pandas openpyxl scikit-learn matplotlib seaborn tabulate
jupyter notebook
```

When run, the notebook writes its six figures to `images/` and five CSV tables (audit, kernel search, metrics, model comparison and test predictions) next to itself; the CSV files are not committed here.
