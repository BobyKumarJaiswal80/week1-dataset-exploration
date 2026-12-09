import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

# Create output directory for charts
os.makedirs("images", exist_ok=True)

# 1. Load dataset with pandas
df = load_diabetes(as_frame=True).frame

# 2. Inspect shape, column types, missing values, and basic statistics
print("Dataset Shape:", df.shape)
print("\nColumn Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDescriptive Statistics:\n", df.describe().round(3))

# 3. Generate and save 4 exploratory charts
sns.set_theme(style="whitegrid", palette="muted")

# Chart 1: Histogram of Disease Progression Target
plt.figure(figsize=(7, 4.2))
sns.histplot(df["target"], bins=25, kde=True, color="#2b5c8f")
plt.title("Distribution of Quantitative Disease Progression (Target)")
plt.xlabel("Disease Progression Score (1 Year After Baseline)")
plt.ylabel("Patient Count")
plt.tight_layout()
plt.savefig("images/chart1_target_hist.png", dpi=200)
plt.close()

# Chart 2: Regression Scatter Plot of BMI vs. Disease Progression
plt.figure(figsize=(7, 4.2))
sns.regplot(
    data=df,
    x="bmi",
    y="target",
    scatter_kws={"alpha": 0.55, "color": "#4f81bd", "s": 24},
    line_kws={"color": "#c0504d", "lw": 2},
)
plt.title("Body Mass Index (BMI) vs. Disease Progression")
plt.xlabel("Standardized BMI")
plt.ylabel("Disease Progression Score")
plt.tight_layout()
plt.savefig("images/chart2_bmi_reg.png", dpi=200)
plt.close()

# Chart 3: Boxplot of Disease Progression by Encoded Sex Category
df["SexGroup"] = np.where(df["sex"] > 0, "Group A (+0.051)", "Group B (-0.045)")
plt.figure(figsize=(7, 4.2))
sns.boxplot(
    data=df,
    x="SexGroup",
    y="target",
    palette=["#95b3d7", "#d99694"],
    width=0.45,
)
plt.title("Disease Progression Distribution by Encoded Sex Category")
plt.xlabel("Encoded Sex Category")
plt.ylabel("Disease Progression Score")
plt.tight_layout()
plt.savefig("images/chart3_sex_boxplot.png", dpi=200)
plt.close()
df.drop(columns=["SexGroup"], inplace=True)

# Chart 4: Correlation Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Correlation Heatmap of Clinical Features & Disease Progression")
plt.tight_layout()
plt.savefig("images/chart4_corr_heatmap.png", dpi=200)
plt.close()

print("\nAll 4 charts saved inside the 'images/' folder.")
