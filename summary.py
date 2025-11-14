import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
import matplotlib.pyplot as plt

# 1. Load and preprocess the dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(subset=['TotalCharges'], inplace=True)

y = df['Churn'].map({'No': 0, 'Yes': 1})
X = df.drop(['customerID', 'Churn'], axis=1)

# One-hot encode categorical variables
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Scale numerical features
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Define the base model
rf = RandomForestClassifier(random_state=42)

# 4. Define the parameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
}

# 5. Set up GridSearchCV
grid = GridSearchCV(estimator=rf, param_grid=param_grid,
                    scoring='f1', cv=5, n_jobs=-1, verbose=1)

# 6. Fit GridSearchCV on training data
grid.fit(X_train, y_train)
best_rf = grid.best_estimator_

# 7. Evaluation datasets and models
datasets = {
    'Train': (X_train, y_train),
    'Test':  (X_test,  y_test),
}

models = {
    'Default RF': rf,        # Not tuned
    'Tuned RF': best_rf,     # Tuned via GridSearchCV
}

# 8. Collect metrics
records = []

# Fit models on training data only
for model_name, model in models.items():
    model.fit(X_train, y_train)
    for ds_name, (X_ds, y_ds) in datasets.items():
        y_pred = model.predict(X_ds)
        y_proba = model.predict_proba(X_ds)[:, 1]
        records.append({
            'Model': model_name,
            'Dataset': ds_name,
            'F1-score': f1_score(y_ds, y_pred),
            'AUC-ROC': roc_auc_score(y_ds, y_proba),
        })

# 9. Summary DataFrame
df_results = pd.DataFrame(records)

# 10. Pivot for side-by-side comparison
pivot = df_results.pivot(index='Model', columns='Dataset', values=['F1-score', 'AUC-ROC'])

# 11. Compute Train–Test metric gaps
gaps = pivot.xs('Train', axis=1, level=1) - pivot.xs('Test', axis=1, level=1)
gaps.columns = [f"{col} gap (Train–Test)" for col in gaps.columns]

# 12. Final summary
summary = pd.concat([pivot, gaps], axis=1)

# 13. Display result (if running interactively)
try:
    from IPython.display import display
    display(summary)
except ImportError:
    print(summary)

# Optional: Save summary to CSV
summary.to_csv('rf_summary_metrics.csv')
print("Results saved as rf_summary_metrics.csv")
# Replace with the correct column names
test_scores = summary# Print the column names in the summary DataFrame to inspect
print(summary.columns)


# Plotting the bar chart
ax = test_scores.plot(
    kind='bar',
    ylim=(0, 1),
    rot=0,
    figsize=(6, 4),
    title="Default vs. Tuned RF Performance"
)
ax.set_ylabel("Score")

# Add labels to the bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', padding=-14)

# Adjust layout and show the plot
plt.tight_layout()
plt.show()

print(summary.columns)
# Save the bar chart as a PNG file
plot_filename = 'rf_performance_plot.png'
plt.tight_layout()
plt.savefig(plot_filename)  # Save the figure as an image
print(f"Plot saved as {plot_filename}")

# Save the results (F1-score and AUC-ROC) to a CSV file
results_filename = 'rf_performance_results.csv'
test_scores.to_csv(results_filename)  # Save the performance metrics to CSV
print(f"Results saved as {results_filename}")

# Show the plot
plt.show()