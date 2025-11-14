import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")  
X = df.drop(['customerID', 'Churn'], axis=1)  # Drop ID and target
y = df['Churn']  # Target variable

X = pd.get_dummies(X)  # Convert categoricals to numeric

# Fit model

model = RandomForestClassifier()
model.fit(X, y)

# Plot feature importances
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(10,6))
plt.barh(features, importances)
plt.xlabel("Importance")
plt.title("Feature Importance")
plt.tight_layout()
plt.show()
