import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# This script lives in notebook/. The model files are saved one level up,
# in the project root next to app.py.
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "featured_jobs.csv"

MODEL_OUT = BASE_DIR.parent / "salary_prediction_model.pkl"
META_OUT = BASE_DIR.parent / "salary_prediction_meta.json"

TARGET = "Avg_Salary"


# ============================================================
# 1. LOAD DATA
# ============================================================
# NOTE: all skill/tool *_yn columns are created in the feature
# engineering notebook (02). This script only READS the CSV; it
# never modifies it.

print("=" * 70)
print("SALARY PREDICTION MODEL TRAINING")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH}. Run notebooks 01 and 02 first, "
        "and keep featured_jobs.csv next to this script."
    )

df = pd.read_csv(DATA_PATH)

print(f"\nReading from: {DATA_PATH}")
print(f"Loaded dataset: {df.shape}")

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found in {DATA_PATH}."
    )

df = df.dropna(subset=[TARGET]).copy()

print(f"Rows after removing missing salaries: {len(df)}")


# ============================================================
# 2. FEATURE SELECTION
# ============================================================

categorical_features = [
    "Job_Simplified",
    "Job_State",
    "Experience_Group",
    "Sector",
    "Size",
    "Type of ownership",
    "Revenue",
]

numeric_base_features = [
    "Rating",
    "Company_Age",
    "Remote_Job",
    "Senior_Flag",
    "Manager_Flag",
]

# Skill/tool columns are detected automatically (Python_yn, SQL_yn, ...)
skill_features = [
    c for c in df.columns
    if c.strip().lower().endswith("_yn")
]

numeric_features = numeric_base_features + skill_features

all_features = categorical_features + numeric_features

missing = [c for c in all_features if c not in df.columns]

if missing:
    raise ValueError(
        f"\nMissing required columns:\n{missing}\n\n"
        f"Available columns are:\n{list(df.columns)}"
    )

print("\nFeatures being used:")
print(f"Categorical features : {len(categorical_features)}")
print(f"Base numeric features: {len(numeric_base_features)}")
print(f"Skill features       : {len(skill_features)}")
print(f"Total input features : {len(all_features)}")

print("\nSkill columns detected:")
print(skill_features)


# ============================================================
# 3. CREATE X AND y
# ============================================================

X = df[all_features].copy()
y = df[TARGET].copy()

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

print("\nTrain / Test split:")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows : {len(X_test)}")


# ============================================================
# 5. PREPROCESSING
# ============================================================

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_transformer, categorical_features),
        ("numeric", numeric_transformer, numeric_features),
    ]
)


# ============================================================
# 6. DEFINE MODELS
# ============================================================

models = {

    "Ridge": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=10)),
        ]
    ),

    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=3,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    ),

    "Gradient Boosting": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.05,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
}


# ============================================================
# 7. 5-FOLD CROSS-VALIDATION  (used to SELECT the model)
# ============================================================

print("\n" + "=" * 70)
print("5-FOLD CROSS-VALIDATION")
print("=" * 70)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

cv_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    cv_mae = -scores.mean()
    cv_std = scores.std()

    cv_results.append(
        {
            "Model": name,
            "CV_MAE": cv_mae,
            "CV_MAE_std": cv_std,
        }
    )

    print(f"{name:<20} MAE: {cv_mae:.2f}K (± {cv_std:.2f})")

cv_df = (
    pd.DataFrame(cv_results)
    .sort_values("CV_MAE")
    .reset_index(drop=True)
)


# ============================================================
# 8. TRAIN BASELINE MODELS  (test scores are for REPORTING only)
# ============================================================

print("\n" + "=" * 70)
print("BASELINE TEST RESULTS")
print("=" * 70)

test_results = []
fitted_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    fitted_models[name] = model

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae_i = mean_absolute_error(y_test, test_pred)
    test_rmse_i = np.sqrt(mean_squared_error(y_test, test_pred))
    test_r2_i = r2_score(y_test, test_pred)

    train_test_gap = test_mae_i - train_mae

    test_results.append(
        {
            "Model": name,
            "Train_MAE": train_mae,
            "Test_MAE": test_mae_i,
            "Train_Test_Gap": train_test_gap,
            "Test_RMSE": test_rmse_i,
            "Test_R2": test_r2_i,
        }
    )

    print(f"Train MAE      : {train_mae:.2f}K")
    print(f"Test MAE       : {test_mae_i:.2f}K")
    print(f"Test RMSE      : {test_rmse_i:.2f}K")
    print(f"Test R²        : {test_r2_i:.3f}")
    print(f"Train-Test Gap : {train_test_gap:.2f}K")


results_df = (
    pd.DataFrame(test_results)
    .sort_values("Test_MAE")
    .reset_index(drop=True)
)

print("\n")
print(results_df.to_string(index=False))


# ============================================================
# 9. SELECT BEST BASELINE MODEL  (by CROSS-VALIDATED MAE)
# ============================================================
# The model is chosen using CV on the training data only, so the
# held-out test set stays untouched for the final evaluation.

best_name = cv_df.iloc[0]["Model"]

best_model = fitted_models[best_name]

baseline_cv_mae = float(
    cv_df.loc[cv_df["Model"] == best_name, "CV_MAE"].iloc[0]
)

baseline_test_mae = float(
    results_df.loc[results_df["Model"] == best_name, "Test_MAE"].iloc[0]
)

print("\n" + "=" * 70)
print(f"BEST BASELINE MODEL (by CV MAE): {best_name}")
print("=" * 70)


# ============================================================
# 10. HYPERPARAMETER TUNING
# ============================================================

tuning_used = False
best_params = None

if best_name != "Ridge":

    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING")
    print("=" * 70)

    base_model = models[best_name].named_steps["model"]

    if best_name == "Random Forest":

        param_grid = {
            "model__n_estimators": [200, 300, 400],
            "model__max_depth": [6, 8, 12],
            "model__min_samples_leaf": [2, 3, 5],
        }

    else:

        # Gradient Boosting
        param_grid = {
            "model__n_estimators": [150, 200, 300],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.05, 0.10],
        }

    grid_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", base_model),
        ]
    )

    grid_search = GridSearchCV(
        estimator=grid_pipeline,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=cv,  # same folds as the model comparison above
        n_jobs=-1,
    )

    grid_search.fit(X_train, y_train)

    tuned_cv_mae = -grid_search.best_score_

    tuned_predictions = grid_search.predict(X_test)

    tuned_test_mae = mean_absolute_error(y_test, tuned_predictions)

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print(f"\nBaseline CV MAE  : {baseline_cv_mae:.2f}K")
    print(f"Tuned CV MAE     : {tuned_cv_mae:.2f}K")
    print(f"Baseline Test MAE: {baseline_test_mae:.2f}K  (for information)")
    print(f"Tuned Test MAE   : {tuned_test_mae:.2f}K  (for information)")

    # The decision uses CV only, never the test set.
    if tuned_cv_mae < baseline_cv_mae:

        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        tuning_used = True

        print("\n✓ Tuning improved the CV MAE. Using tuned model.")

    else:

        print("\nTuning did not improve CV MAE. Using the baseline model.")


# ============================================================
# 11. FINAL MODEL EVALUATION  (first and only test-set verdict)
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL EVALUATION")
print("=" * 70)

final_pred = best_model.predict(X_test)

final_mae = mean_absolute_error(y_test, final_pred)
final_rmse = np.sqrt(mean_squared_error(y_test, final_pred))
final_r2 = r2_score(y_test, final_pred)


# ============================================================
# 12. ACTUAL VS PREDICTED
# ============================================================

comparison = pd.DataFrame(
    {
        "Actual_Salary": y_test.values,
        "Predicted_Salary": final_pred,
    }
)

comparison["Absolute_Error"] = (
    comparison["Actual_Salary"] - comparison["Predicted_Salary"]
).abs()

comparison["Error_Percent"] = (
    comparison["Absolute_Error"]
    / comparison["Actual_Salary"].replace(0, np.nan)
) * 100

comparison = comparison.sort_values("Absolute_Error").reset_index(drop=True)

print("\nActual vs Predicted Salary:")
print(comparison.head(30).round(2).to_string(index=False))


# ============================================================
# 13. PREDICTION ACCURACY RANGES
# ============================================================

errors = comparison["Absolute_Error"]

within_10 = (errors <= 10).mean() * 100
within_20 = (errors <= 20).mean() * 100
within_30 = (errors <= 30).mean() * 100

print("\n" + "=" * 70)
print("PREDICTION ACCURACY")
print("=" * 70)

print(f"Within $10K : {within_10:.1f}%")
print(f"Within $20K : {within_20:.1f}%")
print(f"Within $30K : {within_30:.1f}%")

print(f"\nMean Absolute Error: ${final_mae:.1f}K")
print(f"RMSE               : ${final_rmse:.1f}K")
print(f"R²                 : {final_r2:.3f}")


# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================

if hasattr(best_model.named_steps["model"], "feature_importances_"):

    print("\n" + "=" * 70)
    print("TOP 15 FEATURE IMPORTANCES")
    print("=" * 70)

    feature_names = (
        best_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importances = best_model.named_steps["model"].feature_importances_

    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )

    print(importance_df.to_string(index=False))


# ============================================================
# 15. SAVE MODEL
# ============================================================

joblib.dump(best_model, MODEL_OUT)


# ============================================================
# 16. SAVE METADATA FOR STREAMLIT
# ============================================================

meta = {
    "model_name": best_name,
    "target": TARGET,
    "data_path": DATA_PATH.name,
    "n_rows": int(len(df)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(len(all_features)),
    "categorical_features": categorical_features,
    "numeric_base_features": numeric_base_features,
    "skill_features": skill_features,
    "all_features": all_features,

    "categorical_options": {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in categorical_features
    },

    "numeric_ranges": {
        col: [float(df[col].min()), float(df[col].max())]
        for col in numeric_base_features
        if pd.api.types.is_numeric_dtype(df[col])
    },

    "baseline_cv_mae": float(baseline_cv_mae),
    "baseline_test_mae": float(baseline_test_mae),
    "test_mae": float(final_mae),
    "test_rmse": float(final_rmse),
    "test_r2": float(final_r2),
    "within_10k_percent": float(within_10),
    "within_20k_percent": float(within_20),
    "within_30k_percent": float(within_30),
    "tuning_used": tuning_used,
    "best_params": best_params,
}

with open(META_OUT, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE")
print("=" * 70)

print(f"\nSelected model : {best_name}")
print(f"Test MAE       : ${final_mae:.1f}K")
print(f"Test RMSE      : ${final_rmse:.1f}K")
print(f"Test R²        : {final_r2:.3f}")
print(f"Within $10K    : {within_10:.1f}%")
print(f"Within $20K    : {within_20:.1f}%")
print(f"Within $30K    : {within_30:.1f}%")

print(f"\nSaved model    : {MODEL_OUT}")
print(f"Saved metadata : {META_OUT}")

print("\nDone.")