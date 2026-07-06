# 🏡 House Price Prediction with Model Comparison

A machine learning project that predicts house prices using **Linear Regression**, **Random Forest**, and **XGBoost**. The project demonstrates feature engineering, cross-validation, model evaluation, and performance comparison on a synthetic housing dataset.

---

## 📌 Project Overview

The objective of this project is to predict house prices based on house characteristics such as:

* Size (sqft)
* Number of bedrooms
* House age
* Distance from the city

The project also introduces feature engineering and compares the performance of three popular regression algorithms.

---

## 🚀 Features

* Synthetic dataset generation
* Feature engineering
* Train/Test split
* Data standardization using `StandardScaler`
* 5-Fold Cross Validation
* Multiple regression models

  * Linear Regression
  * Random Forest Regressor
  * XGBoost Regressor
* Performance comparison
* Feature importance analysis
* Prediction for a new house
* Professional visualizations

---

## 🧠 Feature Engineering

Three additional features are created to improve the model's ability to learn meaningful relationships.

### 1. Average Room Size

```python
avg_room_size = size_sqft / bedrooms
```

Measures the average space available per bedroom.

---

### 2. Squared Age

```python
age_squared = age_years ** 2
```

Captures non-linear effects of house age.

---

### 3. Size × Distance Interaction

```python
size_distance = size_sqft * dist_km
```

Models the interaction between house size and distance from the city.

---

## 📊 Models Compared

### Linear Regression

* Baseline regression model
* Uses feature scaling with `StandardScaler`
* Easy to interpret using learned coefficients

---

### Random Forest Regressor

* Ensemble learning algorithm
* Builds hundreds of decision trees
* Reduces overfitting through bagging

---

### XGBoost Regressor

* Gradient boosting algorithm
* Sequentially improves predictions
* Often achieves state-of-the-art performance on structured datasets

---

## 📈 Model Evaluation

Each model is evaluated using:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score
* 5-Fold Cross Validation

The project compares all models using the same dataset and evaluation metrics.

---

## 📉 Visualizations

The project generates the following plots:

* Model Comparison (R²)
* Actual vs Predicted Values
* Linear Regression Coefficients
* Random Forest Feature Importance
* XGBoost Feature Importance
* Cross Validation Score Comparison

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* XGBoost

---

## 📂 Project Structure

```text
House-Price-Prediction/
│
├── house_price_compare_3_models.py
├── model_comparison.png
├── actual_vs_predicted.png
├── linear_coefficients.png
├── random_forest_importance.png
├── xgboost_importance.png
├── cross_validation_comparison.png
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/House-Price-Prediction.git
```

Move into the project directory:

```bash
cd House-Price-Prediction
```

Install the required packages:

```bash
pip install numpy pandas matplotlib scikit-learn xgboost
```

---

## ▶️ Run the Project

```bash
python house_price_compare_3_models.py
```

---

## 📋 Learning Outcomes

Through this project, you will learn:

* Regression analysis
* Feature engineering
* Machine learning pipelines
* Cross-validation
* Ensemble learning
* Model comparison
* Performance metrics
* Feature importance interpretation

---

## 🔮 Future Improvements

* Use the real Ames Housing dataset from Kaggle
* Add Ridge and Lasso Regression
* Perform hyperparameter tuning with `GridSearchCV`
* Implement SHAP explainability
* Save trained models using `joblib`
* Build an interactive web application using Streamlit

---

## 📄 License

This project is open-source and available under the MIT License.

---

## 👩‍💻 Author

**Sulagna Routray**

If you found this project useful, consider giving it a ⭐ on GitHub!
