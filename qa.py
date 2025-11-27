import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

# For the interactive dataframe display in the UI
from caas_jupyter_tools import display_dataframe_to_user

np.random.seed(42)

n = 400

# Generate synthetic QA/project features
lines_of_code = np.random.poisson(lam=2000, size=n) + np.random.randint(0, 1000, size=n)
num_tests = np.random.poisson(lam=120, size=n)
code_coverage = np.clip(np.random.normal(loc=75, scale=10, size=n), 20, 100)  # percentage
complexity = np.clip(np.random.normal(loc=10, scale=4, size=n), 1, 40)  # cyclomatic-like score
prior_defects = np.random.poisson(lam=5, size=n)
reviewer_experience = np.random.normal(loc=4, scale=2, size=n)  # years
time_spent_testing_hours = np.clip(np.random.normal(loc=60, scale=25, size=n), 1, 300)
env_flakiness_score = np.clip(np.random.beta(a=2, b=5, size=n) * 10, 0, 10)  # 0-10
days_since_release = np.random.randint(0, 365, size=n)
module_size = np.clip(np.random.normal(loc=50, scale=30, size=n), 1, 500)  # files count

# Construct a target: defects_found (continuous) - mix of features + noise
# Give reasonable coefficients and non-linear interactions to make regression non-trivial
target = (
    0.003 * lines_of_code
    - 0.2 * np.log1p(num_tests)
    - 0.15 * code_coverage
    + 0.8 * complexity
    + 1.5 * prior_defects
    - 0.6 * reviewer_experience
    + 0.02 * time_spent_testing_hours
    + 0.7 * env_flakiness_score
    + 0.01 * days_since_release
    + 0.05 * module_size
)
# Add non-linear bump for very large modules
target += 0.0005 * np.maximum(0, module_size - 120) ** 1.8

# Add noise
noise = np.random.normal(loc=0, scale=5, size=n)
defects_found = np.clip(target + noise, 0, None)  # defects cannot be negative

# Build DataFrame
df = pd.DataFrame({
    "lines_of_code": lines_of_code,
    "num_tests": num_tests,
    "code_coverage_pct": np.round(code_coverage, 2),
    "complexity": np.round(complexity, 2),
    "prior_defects": prior_defects,
    "reviewer_experience_years": np.round(reviewer_experience, 2),
    "time_spent_testing_hours": np.round(time_spent_testing_hours, 2),
    "env_flakiness_score": np.round(env_flakiness_score, 2),
    "days_since_release": days_since_release,
    "module_size_files": np.round(module_size, 2),
    "defects_found": np.round(defects_found, 2)
})

# Save to Excel
out_path = "/mnt/data/qa_regression_data.xlsx"
df.to_excel(out_path, index=False)

# Display first 12 rows to the user interactively
display_dataframe_to_user("QA Regression Sample (first 12 rows)", df.head(12))

# Prepare data for regression
X = df.drop(columns=["defects_found"])
y = df["defects_found"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Fit Random Forest Regressor
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Calculate metrics
def regression_metrics(y_true, y_pred):
    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred, squared=False),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

metrics_lr = regression_metrics(y_test, y_pred_lr)
metrics_rf = regression_metrics(y_test, y_pred_rf)

print("Linear Regression metrics (on test set):")
for k, v in metrics_lr.items():
    print(f"  {k}: {v:.4f}")

print("\nRandom Forest Regression metrics (on test set):")
for k, v in metrics_rf.items():
    print(f"  {k}: {v:.4f}")

# Feature importances from Random Forest
feat_importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 8 feature importances (Random Forest):")
print(feat_importances.head(8).round(4))

# Plot: Actual vs Predicted (one plot per model, per tool rules)
plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred_lr)
plt.xlabel("Actual defects_found")
plt.ylabel("Predicted defects_found (Linear Regression)")
plt.title("Actual vs Predicted — Linear Regression")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred_rf)
plt.xlabel("Actual defects_found")
plt.ylabel("Predicted defects_found (Random Forest)")
plt.title("Actual vs Predicted — Random Forest")
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot: Feature importances bar chart
plt.figure(figsize=(7,5))
feat_importances.head(10).plot(kind="bar")
plt.ylabel("Importance")
plt.title("Top Feature Importances (Random Forest)")
plt.tight_layout()
plt.show()

# Save a CSV version too for convenience
csv_out = "/mnt/data/qa_regression_data.csv"
df.to_csv(csv_out, index=False)

print(f"\nFiles created:\n - Excel: {out_path}\n - CSV: {csv_out}")

# Provide a small sample of predictions to view
results_df = X_test.copy()
results_df["actual_defects"] = y_test
results_df["pred_lr"] = np.round(y_pred_lr, 2)
results_df["pred_rf"] = np.round(y_pred_rf, 2)
results_df = results_df.reset_index(drop=True)
display_dataframe_to_user("Sample predictions (first 12 rows)", results_df.head(12))

# End of notebook cell outputs. The files are available at the printed paths.
