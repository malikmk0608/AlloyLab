import pandas as pd
import numpy as np

df = pd.read_csv("cleaned_steel.csv")

features = [
    "Al", "Cu", "Mn", "N", "Ni", "Ti",
    "S", "Fe", "Zr", "P", "Si", "V",
    "Mo", "Co", "C", "Nb", "B", "Cr"
]

X = df[features]
y = df[["YS", "UTS"]]

print("Input shape:", X.shape)
print("Target shape:", y.shape)

from sklearn.model_selection import GroupShuffleSplit

groups = pd.util.hash_pandas_object(
    X.round(6), index=False
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("Overlapping compositions:",
      len(set(groups.iloc[train_idx]) &
          set(groups.iloc[test_idx])))


from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)


from sklearn.model_selection import GroupKFold, cross_val_score

cv = GroupKFold(n_splits=5)

scores = cross_val_score(
    model,
    X_train,
    y_train,
    groups=groups.iloc[train_idx],
    cv=cv,
    scoring="neg_mean_absolute_error"
)

print("Linear Regression MAE:", -scores.mean())


from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=220,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    groups=groups.iloc[train_idx],
    cv=cv,
    scoring="neg_mean_absolute_error"
)

print("Random Forest MAE:", -rf_scores.mean())

from sklearn.ensemble import ExtraTreesRegressor

et_model = ExtraTreesRegressor(
    n_estimators=220,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

et_model.fit(X_train, y_train)

et_scores = cross_val_score(
    et_model,
    X_train,
    y_train,
    groups=groups.iloc[train_idx],
    cv=cv,
    scoring="neg_mean_absolute_error"
)

print("Extra Trees MAE:", -et_scores.mean())

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

gb_model = MultiOutputRegressor(
    GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
)

gb_model.fit(X_train, y_train)

gb_scores = cross_val_score(
    gb_model,
    X_train,
    y_train,
    groups=groups.iloc[train_idx],
    cv=cv,
    scoring="neg_mean_absolute_error"
)

print("Gradient Boosting MAE:", -gb_scores.mean())

best_model = et_model

y_pred = best_model.predict(X_test)

print("Predicted values:")
print(y_pred[:5])

print("Actual values:")
print(y_test.head())

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

for i, target in enumerate(["YS", "UTS"]):

    actual = y_test[target]
    predicted = y_pred[:, i]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\nResults for {target}:")
    print(f"MAE: {mae:.2f} MPa")
    print(f"RMSE: {rmse:.2f} MPa")
    print(f"R2 Score: {r2:.4f}")
    
    
X_processed = df[features + ["Cluster label"]]

Xp_train = X_processed.iloc[train_idx]
Xp_test = X_processed.iloc[test_idx]

print("New input shape:", X_processed.shape)
print(df["Cluster label"].value_counts())


from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

preprocessor = ColumnTransformer([
    ("composition", "passthrough", features),
    ("processing", OneHotEncoder(handle_unknown="ignore"),
     ["Cluster label"])
])

processed_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        n_estimators=220,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ))
])

processed_model.fit(Xp_train, y_train)

processed_scores = cross_val_score(
    processed_model,
    Xp_train,
    y_train,
    groups=groups.iloc[train_idx],
    cv=cv,
    scoring="neg_mean_absolute_error"
)

print("Processing-aware MAE:",
      -processed_scores.mean())


yp_pred = processed_model.predict(Xp_test)

print("\nProcessing-aware predictions:")
print(yp_pred[:5])

print("\nActual values:")
print(y_test.head())

for i, target in enumerate(["YS", "UTS"]):

    actual = y_test[target]
    predicted = yp_pred[:, i]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\nProcessing-aware results for {target}:")
    print(f"MAE: {mae:.2f} MPa")
    print(f"RMSE: {rmse:.2f} MPa")
    print(f"R2 Score: {r2:.4f}")
    
    
    
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

for i, target in enumerate(["YS", "UTS"]):

    actual = y_test[target]
    predicted = yp_pred[:, i]

    ax[i].scatter(actual, predicted, alpha=0.6)

    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())

    ax[i].plot(
        [low, high],
        [low, high],
        "r--"
    )

    ax[i].set_xlabel("Actual Strength (MPa)")
    ax[i].set_ylabel("Predicted Strength (MPa)")
    ax[i].set_title(f"Actual vs Predicted - {target}")
    ax[i].set_aspect("equal", adjustable="box")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.show()


model_names = [
    "Linear Regression",
    "Random Forest",
    "Gradient Boosting",
    "Extra Trees",
    "Extra Trees + Processing"
]

mae_values = [
    -scores.mean(),
    -rf_scores.mean(),
    -gb_scores.mean(),
    -et_scores.mean(),
    -processed_scores.mean()
]

plt.figure(figsize=(10, 6))

bars = plt.barh(
    model_names,
    mae_values,
    color=["gray", "steelblue", "steelblue",
           "steelblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.2f", padding=5)

plt.xlabel("Cross-validation MAE (MPa)")
plt.title("ML Model Performance Comparison")
plt.xlim(0, max(mae_values) * 1.15)
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()


from sklearn.inspection import permutation_importance

importance = permutation_importance(
    processed_model,
    Xp_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=10,
    random_state=42
)

feature_imp = pd.Series(
    importance.importances_mean,
    index=Xp_test.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(feature_imp)

plt.figure(figsize=(10, 6))

feature_imp.plot(kind="barh", color="steelblue")

plt.gca().invert_yaxis()
plt.xlabel("Increase in MAE (MPa)")
plt.title("Feature Importance Analysis")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()


import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/composition_model.pkl")

joblib.dump(processed_model, "models/processing_model.pkl")

joblib.dump(features, "models/features.pkl")

print("\nAll models saved successfully!")