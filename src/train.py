import os
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, recall_score, f1_score
from xgboost import XGBClassifier
from preprocess import load_data, clean_data, encode_features, split_data

MODELS_DIR = "models"


def build_models(neg, pos):
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            scale_pos_weight=neg / pos, eval_metric="logloss", random_state=42
        ),
    }


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"\n=== {name} (Test) ===")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")


if __name__ == "__main__":
    print("بدأ التشغيل...")
    df = clean_data(load_data())
    X, y = encode_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    models = build_models(neg, pos)

    # 1. الاختيار بالـCross-Validation على Train فقط
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}
    print("\n=== 5-Fold CV على Train (Recall) ===")
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="recall", n_jobs=-1)
        cv_scores[name] = scores.mean()
        print(f"{name:<22} mean={scores.mean():.3f}  std={scores.std():.3f}")

    best_name = max(cv_scores, key=cv_scores.get)
    print(f"\nأفضل موديل حسب CV: {best_name}")

    # 2. تدريب الأفضل على Train كامل وتقييمه على Test مرة واحدة
    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    evaluate(best_name, best_model, X_test, y_test)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    print("\nاتحفظ في models/best_model.pkl")