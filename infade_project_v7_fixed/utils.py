"""
utils.py  —  Core pipeline for Insurance Fraud Detection
Handles: data loading, feature engineering, preprocessing,
         model training, prediction, and SHAP explanations.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection  import train_test_split
from sklearn.utils            import resample
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import (RandomForestClassifier,
                                     GradientBoostingClassifier,
                                     VotingClassifier)
from sklearn.metrics         import (accuracy_score, f1_score, precision_score,
                                     recall_score, roc_auc_score,
                                     confusion_matrix, roc_curve,
                                     classification_report)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(BASE_DIR, "data", "insurance_claims.csv")
MODEL_DIR    = os.path.join(BASE_DIR, "saved_models")
MODEL_PATH   = os.path.join(MODEL_DIR, "best_model.pkl")
PREP_PATH    = os.path.join(MODEL_DIR, "preprocessor.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "results.pkl")

# ── Column definitions ─────────────────────────────────────────────────────────
TARGET = "fraud_reported"

CAT_COLS = [
    "insured_education_level", "insured_occupation", "insured_hobbies",
    "insured_relationship",    "incident_type",       "collision_type",
    "incident_severity",       "authorities_contacted","property_damage",
    "police_report_available", "auto_make",
]

IGNORE_COLS = [TARGET]


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    # FIX: treat missing authorities_contacted as 'None' category (not filled with mode)
    df["authorities_contacted"] = df["authorities_contacted"].fillna("None")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["claim_to_premium_ratio"] = (
        df["total_claim_amount"] / (df["policy_annual_premium"] + 1)
    ).round(4)
    threshold = df["total_claim_amount"].quantile(0.75)
    df["high_claim_flag"] = (df["total_claim_amount"] > threshold).astype(int)
    df["no_report_no_witness"] = (
        (df["police_report_available"] == "NO") & (df["witnesses"] == 0)
    ).astype(int)
    df["late_night_incident"] = df["incident_hour_of_the_day"].apply(
        lambda h: 1 if (h >= 22 or h <= 6) else 0
    )
    df["vehicle_age"] = 2024 - df["auto_year"]
    df["claim_parts_sum"] = (
        df["injury_claim"] + df["property_claim"] + df["vehicle_claim"]
    )
    df["claim_mismatch"] = (
        abs(df["total_claim_amount"] - df["claim_parts_sum"])
    ).round(2)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def preprocess(df: pd.DataFrame, fit: bool = True,
               encoders: dict = None, scaler: object = None,
               feature_cols: list = None):
    df = engineer_features(df)

    # FIX: map 'None' string (from form) to keep it consistent with training
    # (training data NaN was filled to 'None', so 'None' is a valid class)
    if "authorities_contacted" in df.columns:
        df["authorities_contacted"] = df["authorities_contacted"].replace(
            {np.nan: "None", "nan": "None"}
        )

    # Replace placeholder '?' with NaN
    df.replace("?", np.nan, inplace=True)

    # Fill missing categoricals with mode
    for col in CAT_COLS:
        if col in df.columns:
            mode_val = df[col].mode()
            fill_val = mode_val[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

    # Fill missing numerics with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Encode categoricals
    if fit:
        encoders = {}
        for col in CAT_COLS:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
    else:
        for col in CAT_COLS:
            if col in df.columns and col in encoders:
                le = encoders[col]
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in le.classes_ else le.classes_[0]
                )
                df[col] = le.transform(df[col])

    # Build feature matrix
    drop = IGNORE_COLS + ["auto_year"]
    feature_cols_now = [c for c in df.columns if c not in drop]

    if not fit and feature_cols is not None:
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
        feature_cols_now = feature_cols

    X = df[feature_cols_now].copy()

    if fit:
        scaler = StandardScaler()
        X[X.columns] = scaler.fit_transform(X)
    else:
        X[X.columns] = scaler.transform(X)

    y = None
    if TARGET in df.columns:
        y = (df[TARGET] == "Y").astype(int)

    return X, y, encoders, scaler, feature_cols_now


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def train_models(df: pd.DataFrame,
                 model_choice: str = "Voting Ensemble",
                 n_estimators: int = 100,
                 max_depth: int    = 5,
                 learning_rate: float = 0.1,
                 apply_smote: bool = True) -> tuple:

    X, y, encoders, scaler, feat_cols = preprocess(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if apply_smote:
        # Oversample minority class to balance training data
        X_df = pd.DataFrame(X_train)
        y_s  = pd.Series(y_train.values)
        X_maj = X_df[y_s == 0]
        y_maj = y_s[y_s == 0]
        X_min = X_df[y_s == 1]
        y_min = y_s[y_s == 1]
        X_min_up = resample(X_min, replace=True, n_samples=len(X_maj), random_state=42)
        y_min_up  = resample(y_min, replace=True, n_samples=len(y_maj), random_state=42)
        X_train = pd.concat([X_maj, X_min_up])
        y_train  = pd.concat([y_maj, y_min_up])

    lr = LogisticRegression(max_iter=3000, C=0.5, random_state=42)

    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_split=5, class_weight="balanced", random_state=42
    )

    gb = GradientBoostingClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, subsample=0.8,
        random_state=42
    )

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("gb", gb)],
        voting="soft", weights=[1, 2, 2]
    )

    model_map = {
        "Logistic Regression": lr,
        "Random Forest":       rf,
        "Gradient Boosting":   gb,
        "Voting Ensemble":     ensemble,
    }

    results = {}
    for name, model in model_map.items():
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        results[name] = {
            "accuracy" : round(accuracy_score(y_test, y_pred)  * 100, 2),
            "f1"       : round(f1_score(y_test, y_pred)        * 100, 2),
            "precision": round(precision_score(y_test, y_pred) * 100, 2),
            "recall"   : round(recall_score(y_test, y_pred)    * 100, 2),
            "auc"      : round(roc_auc_score(y_test, y_proba)  * 100, 2),
            "cm"       : confusion_matrix(y_test, y_pred).tolist(),
            "fpr"      : fpr.tolist(),
            "tpr"      : tpr.tolist(),
            "report"   : classification_report(y_test, y_pred,
                             target_names=["Legitimate","Fraud"]),
        }

    os.makedirs(MODEL_DIR, exist_ok=True)
    best_model = model_map[model_choice]

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump({"encoders": encoders, "scaler": scaler,
                 "feature_cols": feat_cols}, PREP_PATH)
    joblib.dump({"results": results, "selected": model_choice,
                 "X_test": X_test, "y_test": y_test,
                 "feature_cols": feat_cols}, RESULTS_PATH)

    return results, model_choice


# ══════════════════════════════════════════════════════════════════════════════
# 5. PREDICT A SINGLE CLAIM
# ══════════════════════════════════════════════════════════════════════════════
def predict_claim(claim_dict: dict) -> tuple:
    """
    Returns (prediction, probability, shap_dict)
    prediction  : 0 = Legitimate, 1 = Fraud
    probability : float 0-1 (fraud probability)
    shap_dict   : {feature_name: shap_value} for top features
    """
    if not model_exists():
        raise RuntimeError("No trained model found. Train first.")

    model = joblib.load(MODEL_PATH)
    prep  = joblib.load(PREP_PATH)
    encoders     = prep["encoders"]
    scaler       = prep["scaler"]
    feature_cols = prep["feature_cols"]

    df_input = pd.DataFrame([claim_dict])
    X, _, _, _, _ = preprocess(
        df_input, fit=False,
        encoders=encoders, scaler=scaler, feature_cols=feature_cols
    )

    proba = float(model.predict_proba(X)[0][1])
    pred  = int(proba >= 0.5)
    shap_vals = _get_shap(model, X, feature_cols)

    return pred, proba, shap_vals


# ══════════════════════════════════════════════════════════════════════════════
# 6. SHAP / FEATURE IMPORTANCE EXPLANATIONS
# ══════════════════════════════════════════════════════════════════════════════
def _get_shap(model, X, feature_cols) -> dict:
    """
    Try SHAP first; fall back to feature importances from the best
    sub-estimator in the ensemble (RF or GB), weighted by the prediction.
    """
    try:
        import shap
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[1]
            sv = sv[0]
        except Exception:
            try:
                rf_model  = model.named_estimators_.get("rf") or model.named_estimators_.get("gb")
                explainer = shap.TreeExplainer(rf_model)
                sv = explainer.shap_values(X)
                if isinstance(sv, list):
                    sv = sv[1]
                sv = sv[0]
            except Exception:
                return _importance_fallback(model, X, feature_cols)
        impact = dict(zip(feature_cols, sv))
        top = sorted(impact.items(), key=lambda x: abs(x[1]), reverse=True)[:8]
        return {k: round(float(v), 4) for k, v in top}
    except ImportError:
        return _importance_fallback(model, X, feature_cols)
    except Exception:
        return {}


def _importance_fallback(model, X, feature_cols) -> dict:
    """
    When SHAP isn't available, approximate feature importance using the
    ensemble's sub-estimators (RF/GB feature_importances_).
    Returns a pseudo-SHAP dict: positive = pushes toward fraud,
    negative = pushes toward legitimate.
    """
    try:
        # Collect feature importances from tree estimators in the ensemble
        importances = None
        if hasattr(model, "named_estimators_"):
            for name in ("gb", "rf"):
                est = model.named_estimators_.get(name)
                if est is not None and hasattr(est, "feature_importances_"):
                    importances = est.feature_importances_
                    break
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_

        if importances is None:
            return {}

        # Sign: positive importance -> fraud direction if feature value is high
        # Use the actual feature values to determine direction
        x_vals = X.iloc[0].values
        # Mean of training distribution is ~0 (StandardScaler), so:
        # positive value + high importance -> pushes prediction toward fraud
        signed = importances * np.sign(x_vals)
        impact = dict(zip(feature_cols, signed))
        top = sorted(impact.items(), key=lambda x: abs(x[1]), reverse=True)[:8]
        return {k: round(float(v), 4) for k, v in top}
    except Exception:
        return {}


# ══════════════════════════════════════════════════════════════════════════════
# 7. HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def model_exists() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(PREP_PATH)


def get_feature_label(name: str) -> str:
    labels = {
        "claim_to_premium_ratio": "Claim-to-Premium Ratio",
        "total_claim_amount":     "Total Claim Amount",
        "no_report_no_witness":   "No Police Report & No Witness",
        "high_claim_flag":        "High Claim Flag",
        "late_night_incident":    "Late Night Incident",
        "witnesses":              "Number of Witnesses",
        "vehicle_age":            "Vehicle Age",
        "bodily_injuries":        "Bodily Injuries",
        "policy_annual_premium":  "Annual Premium",
        "claim_mismatch":         "Claim Parts Mismatch",
        "claim_parts_sum":        "Sum of Sub-Claims",
        "incident_hour_of_the_day": "Hour of Incident",
        "months_as_customer":     "Months as Customer",
        "age":                    "Customer Age",
        "property_damage":        "Property Damage",
        "policy_deductable":      "Policy Deductible",
    }
    return labels.get(name, name.replace("_", " ").title())
