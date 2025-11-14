import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Load model and test data
best_rf = joblib.load('best_rf_model.pkl')
X_test, y_test = joblib.load('test_data.pkl')

# Predict
y_pred_test = best_rf.predict(X_test)
y_pred_prob = best_rf.predict_proba(X_test)[:, 1]

# Evaluation
cm = confusion_matrix(y_test, y_pred_test)
print("Confusion Matrix:\n", cm)

report = classification_report(y_test, y_pred_test)
print("Classification Report:\n", report)

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', color='blue')
plt.plot([0, 1], [0, 1], linestyle='--', color='red')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
