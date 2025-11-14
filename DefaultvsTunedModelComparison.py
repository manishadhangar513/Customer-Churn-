import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

# Load and preprocess data
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])

y = df['Churn'].map({'No': 0, 'Yes': 1})
X = df.drop(['customerID', 'Churn'], axis=1)

# One-hot encoding
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Standardize numerical columns
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Base model
rf = RandomForestClassifier(random_state=42)

# Hyperparameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
}

# Grid search
grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring='f1',
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid.fit(X_train, y_train)
best_rf = grid.best_estimator_

# Evaluation
datasets = {'Train': (X_train, y_train), 'Test': (X_test, y_test)}
models = {'Default RF': rf, 'Tuned RF': best_rf}
records = []

# Fit models only once on training data
for model_name, model in models.items():
    model.fit(X_train, y_train)  # Only fit on training set

    for ds_name, (X_ds, y_ds) in datasets.items():
        y_pred = model.predict(X_ds)
        y_proba = model.predict_proba(X_ds)[:, 1]
        records.append({
            'Model': model_name,
            'Dataset': ds_name,
            'F1-score': f1_score(y_ds, y_pred),
            'AUC-ROC': roc_auc_score(y_ds, y_proba),
        })

df_results = pd.DataFrame(records)

# Pivot for comparison
pivot = df_results.pivot(index='Model', columns='Dataset', values=['F1-score', 'AUC-ROC'])

# Calculate performance gap
gaps = pivot.xs('Train', axis=1, level=1) - pivot.xs('Test', axis=1, level=1)
gaps.columns = [f"{col} gap (Train–Test)" for col in gaps.columns]

# Final summary table
summary = pd.concat([pivot, gaps], axis=1)

# Flatten MultiIndex columns for plotting
plot_data = pivot.copy()
plot_data.columns = [f"{metric} ({ds})" for metric, ds in plot_data.columns]

# Plotting
plot_filename = 'rf_performance_plot.png'
plot_data.plot(kind='bar', ylim=(0, 1), rot=0, figsize=(8, 5), title="Default vs. Tuned RF Performance")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(plot_filename)
print(f"Plot saved as {plot_filename}")
plt.show()

# Save results
results_filename = 'rf_performance_results.csv'
summary.to_csv(results_filename)
print(f"Results saved as {results_filename}")

