# Applied Machine Learning, Fall 2026

Assignment work for the Applied Machine Learning course, MS Remote Sensing and GIS, Institute of Geographical
Information Systems (IGIS), NUST. One repository for the whole semester, one folder per assignment, published as a
single GitHub Pages site.

**Site:** https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/

**Main page:** https://sohailzulfiqarrao.github.io/ (Web GIS and machine learning together)

## Assignments

| Assignment | Folder | Results page | Report | Notebook |
|---|---|---|---|---|
| 01 – Predicting Evapotranspiration over Islamabad | [`Assignments/Assignment 1/`](Assignments/Assignment%201/) | [open](https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/Assignments/Assignment%201/) | [report](Assignments/Assignment%201/report.md) | [notebook](Assignments/Assignment%201/Islamabd_MLR_Assignment.ipynb) |
| 02 – Clustering E-commerce Product Offers | [`Assignments/Assignment 2/`](Assignments/Assignment%202/) | [open](https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/Assignments/Assignment%202/) | [report](Assignments/Assignment%202/report.md), [PDF](https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/Assignments/Assignment%202/Clustering_Report.pdf) | [notebook](Assignments/Assignment%202/Clustering_Assignment.ipynb), [HTML](https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/Assignments/Assignment%202/Clustering_Assignment.html) |
| 03 – Predicting Above-Ground Biomass with Support Vector Regression | [`Assignments/Assignment 3/`](Assignments/Assignment%203/) | [open](https://sohailzulfiqarrao.github.io/aml-ms25igis-578135/Assignments/Assignment%203/) | [report](Assignments/Assignment%203/report.md) | [notebook](Assignments/Assignment%203/SVR_AGB_Assignment.ipynb) |

## Layout

```
index.html                   landing page listing every assignment
assets/site.css              its stylesheet, shared by every page
assets/neural.css            the landing page theme only (dark, animated); no other page loads it
assets/ml-viz.js             the shared animation loop and the first four panels (regression, k-means,
                             multicollinearity, training loss)
assets/ml-algos.js           nine more: Ward dendrogram, DBSCAN, Gaussian mixture, PCA, over-fitting, k-NN,
                             decision tree, logistic regression, gradient descent
assets/ml-algos2.js          four more: t-SNE and cross-validation on the real Assignment 1 data, random forest, SVM
                             (their plain algorithms are in window.MLVIZ_PURE, checkable without a browser)
assets/ml-data.js            the real Assignment 1 data they use
assets/motif.svg             animated background art (motif-static.svg is the still copy for reduced motion)
Assignments/Assignment 1/    Assignment 01: multiple linear regression
    index.html  report.md  images/  Islamabd_MLR_Assignment.ipynb  Islamabad_Data.csv
Assignments/Assignment 2/    Assignment 02: clustering
    index.html  report.md  images/  Clustering_Assignment.ipynb  Clustering_Assignment.html
    Clustering_Report.pdf  Clustering_Summary_1page.pdf  pricerunner_aggregate.csv  requirements.txt
Assignments/Assignment 3/    Assignment 03: support vector regression
    index.html  report.md  images/  SVR_AGB_Assignment.ipynb  SVM_Regression.xlsx
```

Each new assignment gets its own folder under `Assignments/` and a new card on the landing page.

The landing page links its own scripts and styles with a version number (`?v=20261030`). Change it when those files
change, so a browser never pairs a new page with an old cached script.

The "Machine learning, in motion" section runs only while it is on screen and the tab is visible, and with
`prefers-reduced-motion` each panel is drawn once, in its finished state. The regression is the real NDVI and
evapotranspiration data (a simple fit on all 87 rows, R² 0.794). The multicollinearity panel computes the correlation
matrix and the VIFs from the same file, with the report's IQR capping, and reproduces the report: removing EVI and then
LAI takes every VIF below 5. PCA uses the same eight predictors (PC1 58.1%, PC2 18.5%). t-SNE maps the 87 observations to two dimensions
(a point's 5 nearest neighbours share its evapotranspiration tercile 74% of the time, as in the original eight
dimensions). The cross-validation panel refits the six-predictor regression on the report's five folds and reproduces
the five scores (0.7853, 0.5992, 0.7009, 0.8528, 0.6833; mean 0.7243). The other panels are illustrations on made-up
point clouds with fixed seeds; each algorithm is nonetheless run for real. The filter chips show one family at a time.

## Python on GitHub

Git stores `.py` files and Jupyter notebooks (`.ipynb`) like any other text file, and GitHub shows both: `.py` with
syntax highlighting, notebooks rendered with their code, output and plots. GitHub Pages only serves static files, so
it cannot execute Python; the site links to the rendered notebook and to Google Colab for running it.

## Run it locally

To preview the site, do not open a page by double-clicking it. Serve the repository folder instead, for example with
the VS Code **Live Server** extension (right-click `index.html`, *Open with Live Server*, which opens
`http://127.0.0.1:5500`), or from a terminal:

```
python -m http.server 5500
```

Then open:

| Page | Local address |
|---|---|
| Landing page | `http://127.0.0.1:5500/` |
| Assignment 01 | `http://127.0.0.1:5500/Assignments/Assignment%201/` |
| Assignment 02 | `http://127.0.0.1:5500/Assignments/Assignment%202/` |
| Assignment 03 | `http://127.0.0.1:5500/Assignments/Assignment%203/` |

To run the Assignment 1 notebook, use Jupyter from the `Assignments/Assignment 1` folder, where it finds `Islamabad_Data.csv`:

```
pip install notebook pandas scikit-learn matplotlib seaborn statsmodels tabulate
jupyter notebook
```

Or open it in [Google Colab](https://colab.research.google.com/github/sohailzulfiqarrao/aml-ms25igis-578135/blob/main/Assignments/Assignment%201/Islamabd_MLR_Assignment.ipynb)
and upload the CSV to the session first.

To run the Assignment 2 notebook, use Jupyter from the `Assignments/Assignment 2` folder (about 10 minutes). Its first
cell downloads `pricerunner_aggregate.csv` from this repository if the file is not already beside it:

```
pip install -r requirements.txt
jupyter notebook
```

Or open it in [Google Colab](https://colab.research.google.com/github/sohailzulfiqarrao/aml-ms25igis-578135/blob/main/Assignments/Assignment%202/Clustering_Assignment.ipynb)
and choose Runtime, Run all; there is nothing to upload.

To run the Assignment 3 notebook, use Jupyter from the `Assignments/Assignment 3` folder (about 2 minutes). When it
runs it asks for the data file: a file dialog opens (it may sit behind the browser); choose `SVM_Regression.xlsx`, or
cancel to use that file from the folder:

```
pip install notebook pandas openpyxl scikit-learn matplotlib seaborn tabulate
jupyter notebook
```

Or open it in [Google Colab](https://colab.research.google.com/github/sohailzulfiqarrao/aml-ms25igis-578135/blob/main/Assignments/Assignment%203/SVR_AGB_Assignment.ipynb)
and choose Runtime, Run all; a Choose Files button appears under the cell, where you pick `SVM_Regression.xlsx`.

## Publish updates

Updates are pushed with a local `commit.bat` that stages everything, commits as "Updating coursework" and pushes. It
is listed in `.gitignore`, so it stays on the local machine. Lecture slides, the in-class notebooks and other course
files are kept out of the repository by `.gitignore` too.

---
**Author:** Sohail Zulfiqar, MS GIS & Remote Sensing
