import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Set style for plots
plt.style.use('seaborn-v0_8')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] # Support Chinese
plt.rcParams['axes.unicode_minus'] = False # Support negative signs

# 1. Load Data
data_path = r'g:\A.lsit\05.xiaojia\课程作业\数据\精选数据\1.核心分析数据_含销量与市场规模.csv'
df = pd.read_csv(data_path)

# Rename columns for easier handling
df.rename(columns={
    '年份': 'Year',
    '渗透率(%)': 'Penetration',
    '中国汽车芯片市场规模(亿美元)': 'MarketSize',
    '中国新能源汽车销量(万辆)': 'NEV_Sales'
}, inplace=True)

print("="*50)
print("《新能源汽车渗透率对中国汽车芯片市场规模的驱动效应研究》")
print("="*50)

# ==========================================
# 第一层：描述性统计分析 (Descriptive Analysis)
# ==========================================
print("\n[第一层：描述性统计分析]")
desc_stats = df[['Penetration', 'MarketSize']].describe()
print(desc_stats)
print("\n偏度 (Skewness):")
print(df[['Penetration', 'MarketSize']].skew())
print("\n峰度 (Kurtosis):")
print(df[['Penetration', 'MarketSize']].kurt())

# Visualization 1: Trends over time
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.set_title('新能源汽车渗透率与汽车芯片市场规模走势 (2018-2024)', fontsize=14)
ax1.set_xlabel('年份')
ax1.set_ylabel('渗透率 (%)', color='tab:blue')
ax1.plot(df['Year'], df['Penetration'], color='tab:blue', marker='o', label='渗透率')
ax1.tick_params(axis='y', labelcolor='tab:blue')

ax2 = ax1.twinx()
ax2.set_ylabel('芯片市场规模 (亿美元)', color='tab:red')
ax2.plot(df['Year'], df['MarketSize'], color='tab:red', marker='s', linestyle='--', label='市场规模')
ax2.tick_params(axis='y', labelcolor='tab:red')

fig.tight_layout()
plt.savefig('1_trend_analysis.png')
print("已保存趋势图: 1_trend_analysis.png")

# ==========================================
# 第二层：相关性分析 (Correlation Analysis)
# ==========================================
print("\n[第二层：相关性分析]")
corr_matrix = df[['Penetration', 'MarketSize']].corr(method='pearson')
print("Pearson相关系数矩阵:")
print(corr_matrix)

r_value = corr_matrix.loc['Penetration', 'MarketSize']
print(f"\n渗透率与市场规模的相关系数 r = {r_value:.4f}")
if abs(r_value) > 0.8:
    print(">> 结论：存在极强的高度正相关关系。")
elif abs(r_value) > 0.5:
    print(">> 结论：存在显著的正相关关系。")

# Visualization 2: Scatter Plot
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Penetration', y='MarketSize', data=df, s=100, color='purple')
plt.title('渗透率 vs 芯片市场规模 散点图', fontsize=14)
plt.xlabel('新能源汽车渗透率 (%)')
plt.ylabel('中国汽车芯片市场规模 (亿美元)')
plt.grid(True)
plt.savefig('2_correlation_scatter.png')
print("已保存散点图: 2_correlation_scatter.png")

# ==========================================
# 第三层：回归分析 (Regression Analysis)
# ==========================================
print("\n[第三层：回归分析]")
# Dependent Variable (Y): MarketSize
# Independent Variable (X): Penetration
X = df['Penetration']
Y = df['MarketSize']

# Add constant for intercept (β0)
X_const = sm.add_constant(X)

# Fit OLS model
model = sm.OLS(Y, X_const).fit()

print(model.summary())

intercept = model.params['const']
coef = model.params['Penetration']
r_squared = model.rsquared

print(f"\n回归方程: Y = {intercept:.4f} + {coef:.4f} * X")
print(f"解释：新能源汽车渗透率每提升 1%，中国汽车芯片市场规模平均增加 {coef:.4f} 亿美元。")
print(f"模型拟合优度 R² = {r_squared:.4f}，说明渗透率解释了市场规模变动的 {r_squared*100:.2f}%。")

# Visualization 3: Regression Line
plt.figure(figsize=(8, 6))
plt.scatter(X, Y, color='blue', label='实际数据')
plt.plot(X, model.predict(X_const), color='red', linewidth=2, label=f'回归拟合线 (R²={r_squared:.2f})')
plt.title('一元线性回归拟合效果', fontsize=14)
plt.xlabel('新能源汽车渗透率 (%)')
plt.ylabel('中国汽车芯片市场规模 (亿美元)')
plt.legend()
plt.grid(True)
plt.savefig('3_regression_fit.png')
print("已保存回归拟合图: 3_regression_fit.png")

# ==========================================
# 第四层：参数估计 (Parameter Estimation)
# ==========================================
print("\n[第四层：参数估计]")
conf_int = model.conf_int(alpha=0.05) # 95% CI
conf_int.columns = ['Lower CI (2.5%)', 'Upper CI (97.5%)']
print("回归系数的 95% 置信区间:")
print(conf_int)
print(f"\n>> 这意味着我们有 95% 的把握认为，渗透率对市场规模的真实驱动效应在 [{conf_int.loc['Penetration', 'Lower CI (2.5%)']:.4f}, {conf_int.loc['Penetration', 'Upper CI (97.5%)']:.4f}] 之间。")

# ==========================================
# 第五层：假设检验 (Hypothesis Testing)
# ==========================================
print("\n[第五层：假设检验]")
t_stat = model.tvalues['Penetration']
p_val = model.pvalues['Penetration']
f_stat = model.fvalue
f_p_val = model.f_pvalue

print(f"t检验统计量 = {t_stat:.4f}, p值 = {p_val:.4e}")
print(f"F检验统计量 = {f_stat:.4f}, p值 = {f_p_val:.4e}")

if p_val < 0.05:
    print(">> 结论：p < 0.05，拒绝原假设。说明新能源汽车渗透率对中国汽车芯片市场规模有显著的驱动影响。")
else:
    print(">> 结论：p >= 0.05，不能拒绝原假设。影响不显著。")

# ==========================================
# 第六层：模型诊断与预测 (Diagnosis & Prediction)
# ==========================================
print("\n[第六层：模型诊断与预测]")

# 1. Residual Analysis
residuals = model.resid

# Normality test for residuals (Shapiro-Wilk)
shapiro_test = stats.shapiro(residuals)
print(f"残差正态性检验 (Shapiro-Wilk): Statistic={shapiro_test.statistic:.4f}, p-value={shapiro_test.pvalue:.4f}")
if shapiro_test.pvalue > 0.05:
    print(">> 残差服从正态分布 (p > 0.05)")
else:
    print(">> 残差不服从正态分布 (p < 0.05)，需谨慎解读")

# Visualization 4: Residual Plot
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(model.fittedvalues, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('拟合值')
plt.ylabel('残差')
plt.title('残差 vs 拟合值')

plt.subplot(1, 2, 2)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('残差 Q-Q 图')
plt.savefig('4_residual_diagnosis.png')
print("已保存残差诊断图: 4_residual_diagnosis.png")

# 2. Prediction
print("\n--- 预测应用 ---")
# Scenario: If Penetration reaches 45% and 50%
future_penetration = [45, 50, 60]
future_X = sm.add_constant(pd.Series(future_penetration, name='Penetration'))
# Note: statsmodels requires the constant to be present. 
# Since we trained with a constant, we need to provide it manually for prediction or use the formula interface.
# Re-constructing input for prediction correctly:
X_new = pd.DataFrame({'const': 1.0, 'Penetration': future_penetration})
predictions = model.predict(X_new)

print("基于模型的市场规模预测:")
for pen, pred in zip(future_penetration, predictions):
    print(f"当新能源汽车渗透率达到 {pen}% 时，预测中国汽车芯片市场规模为: {pred:.2f} 亿美元")

print("\n" + "="*50)
print("分析完成！")
