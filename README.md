# NYC Airbnb Price Prediction

An end-to-end machine-learning project. It first walks through the standard data-science
workflow on the **California housing** dataset — getting the data, exploring and visualizing
it, preprocessing with scikit-learn pipelines, and training a model — and then applies the
same workflow independently to **New York City Airbnb** listings to predict nightly price.

## Workflow

1. **Get the data** — load and inspect the dataset with pandas.
2. **Visualize** — distributions, boxplots, geographic scatter maps, correlations, and
   a scatter matrix of the key features.
3. **Preprocess** — handle missing values, engineer new features with a custom
   scikit-learn transformer, encode categoricals, and assemble a preprocessing pipeline.
4. **Model** — split into train/test sets and fit a linear-regression model, evaluated
   with mean squared error.

## Datasets

The datasets are **not included** in this repository. To run the notebook, download them
yourself and place them in the paths below:

- `datasets/housing/housing.csv` — [California Housing Prices (Kaggle)](https://www.kaggle.com/datasets/camnugent/california-housing-prices), used for the introductory walkthrough.
- `datasets/airbnb/AB_NYC_2019.csv` — [New York City Airbnb Open Data (Kaggle)](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).

A small helper file, `datasets/housing/city_data.csv` (city coordinates used by the
feature-augmentation example), is included in the repository.

## Tech stack

Python · scikit-learn · pandas · NumPy · SciPy · matplotlib

## Getting started

```bash
pip install -r requirements.txt
jupyter lab Project1.ipynb
```
