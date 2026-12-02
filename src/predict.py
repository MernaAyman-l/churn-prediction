import joblib
import pandas as pd

MODEL_PATH = "models/best_model.pkl"


def load_trained_model(path=MODEL_PATH):
    return joblib.load(path)


def predict_churn(model, X_row):
    # X_row: DataFrame بنفس أعمدة التدريب (30 عمود بعد One-Hot Encoding)
    return float(model.predict_proba(X_row)[0, 1])


if __name__ == "__main__":
    from preprocess import load_data, clean_data, encode_features, split_data

    df = clean_data(load_data())
    X, y = encode_features(df)
    _, X_test, _, y_test = split_data(X, y)

    model = load_trained_model()
    sample = X_test.iloc[[0]]
    proba = predict_churn(model, sample)

    print(f"احتمال Churn للعميل الأول في Test: {proba:.1%}")
    print(f"القيمة الحقيقية: {'Churn' if y_test.iloc[0] == 1 else 'No Churn'}")