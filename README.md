# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn, deployed as an interactive Streamlit app.

## Problem

Customer churn is costly: losing a customer is far more expensive than retaining one. The goal is to identify at-risk customers early so the company can offer retention incentives. Because missing a churning customer costs much more than a false alarm, the model is optimized for **Recall**.

## Dataset

- **Source:** [Telco Customer Churn (Kaggle, IBM sample dataset)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes/No), about 26.5% positive. The data is imbalanced, so Accuracy alone is misleading.

## Approach

1. **Cleaning:** `TotalCharges` is stored as text with 11 blank values (customers with tenure = 0). These are converted to numbers and filled with 0. `customerID` is dropped.
2. **Encoding:** One-Hot Encoding for categorical features, with `drop_first=True` to avoid multicollinearity.
3. **Split:** 80/20 train/test split, stratified to keep the churn ratio equal in both sets.
4. **Models:** Logistic Regression (with `StandardScaler` in a Pipeline), Random Forest, and XGBoost. All use class-imbalance handling (`class_weight` or `scale_pos_weight`).
5. **Selection:** 5-fold Stratified Cross-Validation on the training set only, using Recall as the metric. The test set is used once, for final evaluation.

## Results

Cross-validation (Recall on training folds):

| Model | Mean Recall | Std |
|---|---|---|
| Logistic Regression | 0.801 | 0.036 |
| XGBoost | 0.775 | 0.021 |
| Random Forest | 0.654 | 0.030 |

Final model (Logistic Regression) on the held-out test set:

- **Recall:** 0.786
- **Precision:** 0.507
- **F1-score:** 0.616
- **ROC-AUC:** 0.841

Logistic Regression was selected because it had the highest recall in cross-validation and remains easy to interpret. XGBoost performed nearly as well, so the two are close.

## Project Structure

```
churn-prediction/
├── data/          # raw dataset (CSV)
├── models/        # saved best model (Pipeline)
├── src/
│   ├── preprocess.py   # loading, cleaning, encoding, splitting
│   ├── train.py        # model comparison with CV, saves best model
│   └── predict.py      # loads model and predicts
├── app.py         # Streamlit app
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/train.py     # trains models and saves the best one
streamlit run app.py    # launches the web app
```

## Notes

- The app asks for 7 key features (tenure, monthly charges, contract, internet service, payment method, tech support, online security). The remaining features are set to the most common values in the dataset.
- In the app, `TotalCharges` is approximated as `tenure × monthly charges`. The model was trained on actual `TotalCharges`, so this is an approximation for the demo.

## Screenshot

![Streamlit App](assets/app_screenshot.png)