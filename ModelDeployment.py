# Step 1: Import required libraries
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pickle

# Step 2: Load dataset
X, y = load_iris(return_X_y=True)

# Step 3: Train the model
model = RandomForestClassifier()
model.fit(X, y)

# Step 4: Save the trained model
with open('churn_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved as churn_model.pkl")
