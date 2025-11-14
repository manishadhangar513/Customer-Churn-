import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import roc_curve, roc_auc_score, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np

# --- 1. Load dataset ---
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# --- 2. Drop customerID and handle missing values ---
df.drop("customerID", axis=1, inplace=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

# --- 3. Encode categorical variables ---
for column in df.select_dtypes(include="object").columns:
    df[column] = LabelEncoder().fit_transform(df[column])

# --- 4. Split into features and target ---
X = df.drop("Churn", axis=1)
y = df["Churn"]

# --- 5. Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 6. Train the model ---
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_proba = rf.predict_proba(X_test)[:, 1]

# --- 7. Plot setup ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- a) Learning Curve ---
train_sizes, train_scores, val_scores = learning_curve(
    rf, X_train, y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='f1',
    n_jobs=-1
)
axes[2].plot(train_sizes, train_scores.mean(axis=1), marker='o', label='Train F1')
axes[2].plot(train_sizes, val_scores.mean(axis=1), marker='o', label='Val   F1')
axes[2].set_xlabel("Training Examples")
axes[2].set_ylabel("F1 Score")
axes[2].set_title("Learning Curve: Default RF")
axes[2].legend()

# --- b) ROC Curve ---
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_proba):.3f}")
axes[0].plot([0, 1], [0, 1], 'k--', linewidth=0.8)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve: Default RF")
axes[0].legend()

# --- c) Confusion Matrix ---
ConfusionMatrixDisplay.from_estimator(
    rf, X_test, y_test,
    display_labels=['No Churn', 'Churn'], ax=axes[1]
)
axes[1].set_title("Confusion Matrix: Default RF")

# --- Final plot ---
plt.tight_layout()
plt.show()
