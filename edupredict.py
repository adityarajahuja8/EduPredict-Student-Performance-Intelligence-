# EDA
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay
)

df = pd.read_csv("C:/Users/adity/OneDrive/Desktop/CA 2 Predictive/student_combined_dataset.csv")

print("Dataset Shape:", df.shape)
print("\nFirst Rows:\n", df.head())
print("\nInfo:")
print(df.info())
print("\nSummary Statistics:\n", df.describe().T)


df['pass_fail'] = (df['G3'] >= 10).astype(int)
print("\nPass/Fail Distribution:\n", df['pass_fail'].value_counts())

numeric_df = df.select_dtypes(include=[np.number])
print("\nCorrelation Matrix:\n", numeric_df.corr())
plt.imshow(numeric_df.corr(), cmap='viridis')
plt.colorbar()
plt.xticks(range(len(numeric_df.corr())), numeric_df.corr().columns, rotation=90)
plt.yticks(range(len(numeric_df.corr())), numeric_df.corr().columns)
plt.title("Correlation Matrix")
plt.show()

# Preprocessing
df["avg_prev_grade"] = df[["G1", "G2"]].mean(axis=1)
if {'Dalc', 'Walc'}.issubset(df.columns):
    df["alcohol_mean"] = df[["Dalc", "Walc"]].mean(axis=1)
else:
    df["alcohol_mean"] = 0

binary_cols = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
for col in binary_cols:
    if col in df.columns:
        df[col] = df[col].map({"yes": 1, "no": 0})

support_cols = [c for c in ["schoolsup", "famsup"] if c in df.columns]
df["total_support"] = df[support_cols].sum(axis=1) if support_cols else 0

X = df.drop(columns=["G3", "pass_fail"])
y_reg = df["G3"]
y_clf = df["pass_fail"]

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
if cat_cols:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X[num_cols]), columns=num_cols, index=X.index)

X_train, X_test, y_reg_train, y_reg_test = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)
_, _, y_clf_train, y_clf_test = train_test_split(X_scaled, y_clf, test_size=0.2, random_state=42)

print("\nFinal Shapes:")
print("X:", X_scaled.shape)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_reg_train:", y_reg_train.shape)
print("y_clf_train:", y_clf_train.shape)
print("\nPreprocessing completed.")

# Regression Modeling
reg_results = []

lr = LinearRegression()
lr.fit(X_train, y_reg_train)
pred_lr = lr.predict(X_test)
lr_mse = mean_squared_error(y_reg_test, pred_lr)
reg_results.append({
    "Model": "Linear Regression",
    "MAE": mean_absolute_error(y_reg_test, pred_lr),
    "MSE": lr_mse,
    "RMSE": np.sqrt(lr_mse),
    "R2": r2_score(y_reg_test, pred_lr)
})

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_lr = LinearRegression()
poly_lr.fit(X_train_poly, y_reg_train)
pred_poly = poly_lr.predict(X_test_poly)

poly_mse = mean_squared_error(y_reg_test, pred_poly)
reg_results.append({
    "Model": "Polynomial Regression (deg=2)",
    "MAE": mean_absolute_error(y_reg_test, pred_poly),
    "MSE": poly_mse,
    "RMSE": np.sqrt(poly_mse),
    "R2": r2_score(y_reg_test, pred_poly)
})

dt_reg = DecisionTreeRegressor(random_state=42)
dt_reg.fit(X_train, y_reg_train)
pred_dt = dt_reg.predict(X_test)
dt_mse = mean_squared_error(y_reg_test, pred_dt)
reg_results.append({
    "Model": "Decision Tree Regressor",
    "MAE": mean_absolute_error(y_reg_test, pred_dt),
    "MSE": dt_mse,
    "RMSE": np.sqrt(dt_mse),
    "R2": r2_score(y_reg_test, pred_dt)
})

reg_df = pd.DataFrame(reg_results).set_index("Model").sort_values(by="R2", ascending=False)
print("Regression Completed")

mn, mx = y_reg_test.min(), y_reg_test.max()

plt.figure(figsize=(5,5))
plt.scatter(y_reg_test, pred_lr, alpha=0.6, s=25)
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Actual G3"); plt.ylabel("Predicted G3"); plt.title("Linear Regression: Actual vs Predicted")
plt.tight_layout(); plt.show()

plt.figure(figsize=(5,5))
plt.scatter(y_reg_test, pred_poly, alpha=0.6, s=25, color="green")
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Actual G3"); plt.ylabel("Predicted G3"); plt.title("Polynomial Regression (deg=2): Actual vs Predicted")
plt.tight_layout(); plt.show()

plt.figure(figsize=(5,5))
plt.scatter(y_reg_test, pred_dt, alpha=0.6, s=25, color="orange")
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Actual G3"); plt.ylabel("Predicted G3"); plt.title("Decision Tree Regressor: Actual vs Predicted")
plt.tight_layout(); plt.show()

# Classification Modeling
clf_results = []

log = LogisticRegression(max_iter=1000)
log.fit(X_train, y_clf_train)
pred_log = log.predict(X_test)
prob_log = log.predict_proba(X_test)[:, 1]
clf_results.append({
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(y_clf_test, pred_log),
    "Precision": precision_score(y_clf_test, pred_log, zero_division=0),
    "Recall": recall_score(y_clf_test, pred_log, zero_division=0),
    "F1": f1_score(y_clf_test, pred_log, zero_division=0),
    "AUC": roc_auc_score(y_clf_test, prob_log)
})

dt_clf = DecisionTreeClassifier(random_state=42)
dt_clf.fit(X_train, y_clf_train)
pred_dtc = dt_clf.predict(X_test)
prob_dtc = dt_clf.predict_proba(X_test)[:, 1]
clf_results.append({
    "Model": "Decision Tree Classifier",
    "Accuracy": accuracy_score(y_clf_test, pred_dtc),
    "Precision": precision_score(y_clf_test, pred_dtc, zero_division=0),
    "Recall": recall_score(y_clf_test, pred_dtc, zero_division=0),
    "F1": f1_score(y_clf_test, pred_dtc, zero_division=0),
    "AUC": roc_auc_score(y_clf_test, prob_dtc)
})

knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_clf_train)
pred_knn = knn.predict(X_test)
prob_knn = None
try:
    prob_knn = knn.predict_proba(X_test)[:, 1]
except Exception:
    prob_knn = None

auc_knn = roc_auc_score(y_clf_test, prob_knn) if prob_knn is not None else np.nan
clf_results.append({
    "Model": "KNN (k=7)",
    "Accuracy": accuracy_score(y_clf_test, pred_knn),
    "Precision": precision_score(y_clf_test, pred_knn, zero_division=0),
    "Recall": recall_score(y_clf_test, pred_knn, zero_division=0),
    "F1": f1_score(y_clf_test, pred_knn, zero_division=0),
    "AUC": auc_knn
})

clf_df = pd.DataFrame(clf_results).set_index("Model").sort_values(by="F1", ascending=False)
print("Classification Completed")

best_clf = clf_df.index[0]
pred_map = {
    "Logistic Regression": (pred_log, prob_log),
    "Decision Tree Classifier": (pred_dtc, prob_dtc),
    "KNN (k=7)": (pred_knn, prob_knn)
}
best_preds, best_probs = pred_map[best_clf]
print(f"\nBest classifier by F1: {best_clf}")

# Model Comparison
print("\n=== Regression Comparison ===")
print(reg_df)

print("\n=== Classification Comparison ===")
print(clf_df)

print("Confusion Matrix:\n", confusion_matrix(y_clf_test, best_preds))

ConfusionMatrixDisplay.from_predictions(y_clf_test, best_preds, display_labels=["Fail","Pass"])
plt.title(f"Confusion Matrix - {best_clf}")
plt.tight_layout(); plt.show()

reg_plot = reg_df.sort_values(by="R2", ascending=False)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
reg_plot["R2"].plot(kind="bar")
plt.title("Regression: R² Score")
plt.xticks(rotation=45)

plt.subplot(1,2,2)
reg_plot["RMSE"].plot(kind="bar", color="orange")
plt.title("Regression: RMSE")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Classification plots
clf_plot = clf_df.sort_values(by="F1", ascending=False)

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
clf_plot["AUC"].plot(kind="bar", color="purple")
plt.title("AUC Score Comparison")
plt.ylabel("AUC Score")
plt.xticks(rotation=45)

plt.subplot(1, 2, 2)
fpr_log, tpr_log, _ = roc_curve(y_clf_test, prob_log)
plt.plot(fpr_log, tpr_log, label=f"Logistic (AUC={roc_auc_score(y_clf_test, prob_log):.3f})")
fpr_dt, tpr_dt, _ = roc_curve(y_clf_test, prob_dtc)
plt.plot(fpr_dt, tpr_dt, label=f"DecisionTree (AUC={roc_auc_score(y_clf_test, prob_dtc):.3f})")
if prob_knn is not None:
    fpr_knn, tpr_knn, _ = roc_curve(y_clf_test, prob_knn)
    plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC={roc_auc_score(y_clf_test, prob_knn):.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
clf_plot["Accuracy"].plot(kind="bar")
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.subplot(1, 2, 2)
clf_plot["F1"].plot(kind="bar", color="green")
plt.title("F1 Score Comparison")
plt.ylabel("F1 Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Feature Analysis
coef_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": lr.coef_
}).sort_values(by="Coefficient", key=lambda x: x.abs(), ascending=False)

print("\nTop Linear Regression Features:")
print(coef_df.head(10))

importances = pd.Series(dt_reg.feature_importances_, index=X_train.columns)
print("\nDecision Tree Feature Importance:")
print(importances.sort_values(ascending=False).head(10))

# Insights & Recommendations
print("\nInsights:")
print("- G1 and G2 derived features strongly predict G3.")
print("- Alcohol use shows negative correlation with performance.")
print("- Decision Tree reveals studytime and failures as major factors.")
print("- Logistic Regression gives stable performance for classification.")
print("- Polynomial regression captures additional non-linear effects.")

print("\nRecommendations:")
print("- Students with lower previous grades should receive early interventions.")
print("- Reducing alcohol consumption may improve academic outcomes.")
print("- Improving study habits and consistency helps raise final grades.")
print("- Schools should monitor absence patterns closely.")
