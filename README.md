# Week 1: Explore a Dataset with Pandas

Exploratory Data Analysis (EDA) on the **Scikit-Learn Diabetes Clinical Dataset** (`442` samples, `11` numeric features) using `pandas`, `matplotlib`, and `seaborn`.

## 1. Supervised vs. Unsupervised Learning
- **Reference Article:** [IBM Think — Supervised vs. Unsupervised Learning: What's the Difference?](https://www.ibm.com/think/topics/supervised-vs-unsupervised-learning)
- **Summary:** Supervised learning trains models on historical datasets containing labeled target outcomes so algorithms can classify categories or predict continuous values on new inputs. Unsupervised learning works on raw, unlabeled data without predefined answers, uncovering hidden patterns, clusters, or associations based on feature similarity.
- **Examples:**
  - *Supervised:* House price prediction, email spam filtering.
  - *Unsupervised:* Retail customer segmentation, market basket analysis.

## 2. Dataset Overview
- **Shape:** `(442, 11)`
- **Data Types:** All 11 columns (`age`, `sex`, `bmi`, `bp`, `s1`–`s6`, `target`) are `float64`.
- **Missing Values:** `0` missing values across all columns.

## 3. Visualizations & Insights
1. **Target Distribution (`images/chart1_target_hist.png`):** Disease progression scores span 25 to 346 with a right-skewed distribution centered around a median of 140.5.
2. **BMI vs. Progression (`images/chart2_bmi_reg.png`):** Higher standardized BMI strongly corresponds to elevated disease progression scores along an upward linear trend.
3. **Progression by Sex (`images/chart3_sex_boxplot.png`):** Both sex groups exhibit nearly identical median progression scores and interquartile spreads.
4. **Correlation Heatmap (`images/chart4_corr_heatmap.png`):** BMI ($r = 0.59$) and serum triglycerides `s5` ($r = 0.57$) correlate most strongly with disease progression, while `s1` and `s2` are highly collinear ($r = 0.90$).

## 4. How to Run
```bash
pip install pandas numpy seaborn matplotlib scikit-learn
python explore_dataset.py
