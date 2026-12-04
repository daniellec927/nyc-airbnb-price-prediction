# NYC Airbnb Price Prediction

Predicting nightly price for ~49,000 New York City Airbnb listings (2019 data).

*UCLA course project.*

## What's in it

- **Exploration:** price, reviews, and availability by borough and room type; a map of listings; correlations with price.
- **Feature engineering:** a custom scikit-learn transformer that adds distance to Central Park, review frequency, and an availability ratio.
- **Pipeline:** median imputation → feature augmentation → scaling, plus one-hot encoding for categorical features.
- **Model:** a linear-regression baseline (train MSE 55,251, test MSE 38,779).

## Takeaway

Linear regression underfits: both train and test MSE are high, so a linear model can't capture how price varies. Price is also heavily right-skewed, with a few very expensive listings. Next steps: a log-transformed price, outlier handling, and tree-based models.

## Run it

Download `AB_NYC_2019.csv` from [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) to `datasets/airbnb/`, then:

```bash
pip install -r requirements.txt
jupyter notebook nyc_airbnb_price_prediction.ipynb
```

Python · pandas · NumPy · scikit-learn · matplotlib
