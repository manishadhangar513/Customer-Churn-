from scipy.stats import ttest_rel

# Example arrays of F1-scores from 5 runs
logistic_f1 = [0.79, 0.80, 0.81, 0.78, 0.82]
rf_f1 =       [0.85, 0.84, 0.86, 0.85, 0.87]

t_stat, p_val = ttest_rel(logistic_f1, rf_f1)
print(f"t-statistic: {t_stat}, p-value: {p_val}")
import matplotlib.pyplot as plt

plt.boxplot([logistic_f1, rf_f1], labels=['Logistic', 'Random Forest'])
plt.title("F1-score Comparison")
plt.ylabel("F1-score")
plt.grid(True)
plt.show()
