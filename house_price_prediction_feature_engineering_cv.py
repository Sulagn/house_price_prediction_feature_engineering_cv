# ============================================================
# Project: House Price Prediction with Feature Engineering
# and 5-Fold Cross Validation
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# STEP 1 — Generate Synthetic Dataset
# ============================================================

np.random.seed(42)
n_samples = 300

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
    "price": price.astype(int)
})

print("=" * 60)
print("Dataset Preview")
print("=" * 60)
print(df.head())

# ============================================================
# STEP 2 — Feature Engineering
# ============================================================

df["avg_room_size"] = df["size_sqft"] / df["bedrooms"]
df["age_squared"] = df["age_years"] ** 2
df["size_distance"] = df["size_sqft"] * df["dist_km"]

print("\nEngineered Features Added:")
print(df[["avg_room_size", "age_squared", "size_distance"]].head())

# ============================================================
# STEP 3 — Prepare Data
# ============================================================

X = df[
    [
        "size_sqft",
        "bedrooms",
        "age_years",
        "dist_km",
        "avg_room_size",
        "age_squared",
        "size_distance",
    ]
]

y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# ============================================================
# STEP 4 — Cross Validation
# ============================================================

cv_scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("\n" + "=" * 60)
print("5-Fold Cross Validation")
print("=" * 60)

for i, score in enumerate(cv_scores, 1):
    print(f"Fold {i}: R² = {score:.4f}")

print(f"\nAverage R² : {cv_scores.mean():.4f}")
print(f"Std Dev    : {cv_scores.std():.4f}")

# ============================================================
# STEP 5 — Train Final Model
# ============================================================

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("Test Metrics")
print("=" * 60)
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")

# ============================================================
# STEP 6 — Coefficients
# ============================================================

model = pipeline.named_steps["model"]

coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values("Coefficient")

print("\nLearned Coefficients")
print(coef_df)

# ============================================================
# STEP 7 — Predict New House
# ============================================================

new_house = pd.DataFrame([{
    "size_sqft":1800,
    "bedrooms":3,
    "age_years":10,
    "dist_km":8
}])

new_house["avg_room_size"] = new_house["size_sqft"]/new_house["bedrooms"]
new_house["age_squared"] = new_house["age_years"]**2
new_house["size_distance"] = new_house["size_sqft"]*new_house["dist_km"]

prediction = pipeline.predict(new_house)[0]

print("\nPredicted Price = ₹{:,.0f}".format(prediction))

# ============================================================
# STEP 8 — Visualizations
# ============================================================

plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred, alpha=0.7)
mn=min(y_test.min(), y_pred.min())
mx=max(y_test.max(), y_pred.max())
plt.plot([mn,mx],[mn,mx],'r--')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png",dpi=150)

plt.figure(figsize=(6,5))
residuals=y_test-y_pred
plt.scatter(y_pred,residuals,alpha=0.7)
plt.axhline(0,color='red',linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residual")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("residual_plot.png",dpi=150)

plt.figure(figsize=(7,4))
plt.barh(coef_df["Feature"],coef_df["Coefficient"])
plt.title("Feature Coefficients")
plt.tight_layout()
plt.savefig("feature_coefficients.png",dpi=150)

plt.figure(figsize=(6,4))
plt.bar(range(1,6),cv_scores)
plt.xticks(range(1,6))
plt.ylabel("R²")
plt.xlabel("Fold")
plt.title("Cross Validation Scores")
plt.tight_layout()
plt.savefig("cv_scores.png",dpi=150)

plt.show()

print("\nSaved:")
print(" - actual_vs_predicted.png")
print(" - residual_plot.png")
print(" - feature_coefficients.png")
print(" - cv_scores.png")

print("\nFinished Successfully.")
