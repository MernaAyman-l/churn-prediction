import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()

    # 1. TotalCharges فيها مسافات فاضية، نحوّلها لرقم والقيم الفاضية تبقى 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # 2. customerID مجرد معرّف، مش بيفيد الموديل
    df = df.drop(columns=["customerID"])

    # 3. تحويل الهدف من Yes/No إلى 1/0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def encode_features(df):
    # One-Hot Encoding لكل الأعمدة النصية (ما عدا الهدف)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X = pd.get_dummies(X, drop_first=True)
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    # stratify عشان نحافظ على نسبة Churn (حوالي 26%) في Train وTest
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    X, y = encode_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("Churn في Train:", round(y_train.mean(), 3))
    print("Churn في Test:", round(y_test.mean(), 3))