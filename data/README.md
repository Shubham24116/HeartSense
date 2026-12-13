# Dataset

This folder contains `processed.cleveland.data`, the processed Cleveland subset
from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).
The file is provided by the UCI Machine Learning Repository at:

<https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data>

The processed Cleveland file has 303 patient records and 14 comma-separated
fields: 13 input features and the `num` target. The UCI dataset description
defines `num` as 0 (no presence) through 4 (presence at levels 1–4). For binary
classification, a common documented project choice is to treat 0 as absence and
1–4 as presence; the source data is kept unchanged here and no mapping is done
by the Stage 1 loader.

The source represents some missing values with `?`. `src/data.py` converts
those markers to Pandas missing values (`NaN`) so they can be inspected. No
imputation is performed in this EDA stage.

Source citation: Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R.
Heart Disease. UCI Machine Learning Repository. DOI: 10.24432/C52P4X.
