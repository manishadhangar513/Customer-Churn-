import pandas as pd
from scipy.stats import ttest_ind
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")  # or your dataset's actual name
print(df.columns)


print(df.columns)
df.columns = df.columns.str.strip()  # Remove leading/trailing spaces
print(df.columns)  # Recheck
churned = df[df['Churn'] == 'Yes']['MonthlyCharges']
not_churned = df[df['Churn'] == 'No']['MonthlyCharges']

t_stat, p_val = ttest_ind(churned, not_churned)
print(f"t-statistic: {t_stat}, p-value: {p_val}")
