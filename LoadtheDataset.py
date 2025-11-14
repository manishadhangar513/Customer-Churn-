import pandas as pd
import matplotlib.pyplot as plt


# Load the dataset (adjust path if needed)
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display first 5 rows
print(df.head())

# Display number of rows and columns
print("Shape of dataset:", df.shape)

# Show data types and missing values
print("\nInfo:")
print(df.info())

# Summary statistics
print("\nDescribe:")
print(df.describe())

# Show churn value counts
print("\nChurn count:")
print(df['Churn'].value_counts())
