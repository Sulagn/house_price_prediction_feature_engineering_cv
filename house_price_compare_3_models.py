import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ----------------------------------------------------
# STEP 1 - Generate Synthetic Dataset
# ----------------------------------------------------
np.random.seed(42)
n_samples = 500

size_sqft = np.random.randint(500, 4000, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
age_years = np.random.randint(0, 50, n_samples)
dist_km = np.random.uniform(1, 30, n_samples)

price = (
    150 * size_sqft
    + 20000 * bedrooms
    - 1500 * age_years
    - 5000 * dist_km
    + 50000
    + np.random.normal(0, 30000, n_samples)
)

df = pd.DataFrame({
    "size_sqft": size_sqft,
    "bedrooms": bedrooms,
    "age_years": age_years,
    "dist_km": dist_km,
    "price": price
})

# ----------------------------------------------------
# STEP 2 - Feature Engineering
# ----------------------------------------------------
df["avg_room_size"] = df["size_sqft"] / df["bedrooms"]
df["age_squared"] = df["age_years"] ** 2
df["size_distance"] = df["size_sqft"] * df["dist_km"]

X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------
# STEP 3 - Models
# ----------------------------------------------------
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ),
    "XGBoost": XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
}

results = []
predictions = {}
trained = {}

# ----------------------------------------------------
# STEP 4 - Train / Evaluate
# ----------------------------------------------------
for name, model in models.items():

    print("=" * 60)
    print(name)
    print("=" * 60)

    cv = cross_val_score(model, X, y, cv=5, scoring="r2")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    predictions[name] = pred
    trained[name] = model

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "CV Mean": cv.mean(),
        "CV Std": cv.std()
    })

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)

print("\nModel Comparison")
print(results_df)

# ----------------------------------------------------
# STEP 5 - Prediction
# ----------------------------------------------------
new_house = pd.DataFrame([{
    "size_sqft": 1800,
    "bedrooms": 3,
    "age_years": 10,
    "dist_km": 8
}])

new_house["avg_room_size"] = new_house["size_sqft"] / new_house["bedrooms"]
new_house["age_squared"] = new_house["age_years"] ** 2
new_house["size_distance"] = new_house["size_sqft"] * new_house["dist_km"]

print("\nPrediction for New House")
for name, model in trained.items():
    value = model.predict(new_house)[0]
    print(f"{name:20s}: ₹{value:,.0f}")

# ----------------------------------------------------
# STEP 6 - Visualizations
# ----------------------------------------------------
plt.figure(figsize=(8,5))
plt.bar(results_df["Model"], results_df["R2"])
plt.ylabel("R²")
plt.title("Model Comparison")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(16,5))
for ax, (name, pred) in zip(axes, predictions.items()):
    ax.scatter(y_test, pred, alpha=0.7)
    mn = min(y_test.min(), pred.min())
    mx = max(y_test.max(), pred.max())
    ax.plot([mn,mx],[mn,mx],"r--")
    ax.set_title(name)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)

# Linear coefficients
linear = trained["Linear Regression"].named_steps["model"]
coef = pd.Series(linear.coef_, index=X.columns).sort_values()

plt.figure(figsize=(7,4))
coef.plot(kind="barh")
plt.title("Linear Regression Coefficients")
plt.tight_layout()
plt.savefig("linear_coefficients.png", dpi=150)

# RF importance
rf = pd.Series(
    trained["Random Forest"].feature_importances_,
    index=X.columns
).sort_values()

plt.figure(figsize=(7,4))
rf.plot(kind="barh")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("random_forest_importance.png", dpi=150)

# XGB importance
xgb = pd.Series(
    trained["XGBoost"].feature_importances_,
    index=X.columns
).sort_values()

plt.figure(figsize=(7,4))
xgb.plot(kind="barh")
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig("xgboost_importance.png", dpi=150)

plt.figure(figsize=(8,4))
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    plt.plot(range(1,6), scores, marker="o", label=name)

plt.xticks(range(1,6))
plt.xlabel("Fold")
plt.ylabel("R²")
plt.title("Cross Validation Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("cross_validation_comparison.png", dpi=150)

plt.show()

print("\nFinished Successfully.")
