import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats

# ==========================================
# 配置（学术报告白色主题）
# ==========================================
sns.set_theme(style="white", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
colors = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2"]

# 加载数据
data_path = r'g:\B.比赛\2026统计建模\服务国家芯片战略：新能源汽车渗透率对中国汽车芯片市场的驱动效应实证分析\课程作业：新能源汽车渗透率对中国汽车芯片市场的驱动效应研究\课程报告\数据\精选数据\1.核心分析数据_含销量与市场规模.csv'
df = pd.read_csv(data_path)
df.set_index('年份', inplace=True)

print("="*60)
print("   模型检验模块：严格统计检验   ")
print("="*60)

# Build OLS Model first
X = df[['渗透率(%)', '单车芯片数量(颗)']] # Use 2 vars for VIF demo
X = sm.add_constant(X)
y = df['中国汽车芯片市场规模(亿美元)']
model = sm.OLS(y, X).fit()
residuals = model.resid

# ==========================================
# 检验1：残差正态性（Shapiro-Wilk检验与QQ图）
# 假设：残差应服从正态分布
# ==========================================
print("\n[检验1：正态性检验]")
shapiro_test = stats.shapiro(residuals)
print(f"Shapiro-Wilk检验: 统计量={shapiro_test.statistic:.4f}, p值={shapiro_test.pvalue:.4f}")
if shapiro_test.pvalue > 0.05:
    print(">> 结果：残差服从正态分布（不拒绝原假设）。")
else:
    print(">> 结果：残差不服从正态分布。")

# --- 图15：QQ图与直方图 ---
fig = plt.figure(figsize=(10, 6))
gs = fig.add_gridspec(1, 2)

# 直方图
ax1 = fig.add_subplot(gs[0, 0])
sns.histplot(residuals, kde=True, color=colors[0], ax=ax1, edgecolor='white')
ax1.set_title('残差分布直方图', fontsize=12, fontweight='bold')
ax1.set_xlabel('残差值')

# QQ图
ax2 = fig.add_subplot(gs[0, 1])
stats.probplot(residuals, dist="norm", plot=ax2)
ax2.get_lines()[0].set_markerfacecolor(colors[0])
ax2.get_lines()[0].set_markeredgecolor('white')
ax2.get_lines()[1].set_color(colors[2])
ax2.set_title('正态性检验Q-Q图', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('Veri_Fig15_Normality_Test.png')
print("已保存: Veri_Fig15_Normality_Test.png")

# ==========================================
# 检验2：异方差性（Breusch-Pagan检验）
# 假设：误差方差应保持恒定（同方差性）
# ==========================================
print("\n[检验2：异方差性检验]")
bp_test = het_breuschpagan(residuals, model.model.exog)
labels = ['LM统计量', 'LM检验p值', 'F统计量', 'F检验p值']
print(dict(zip(labels, bp_test)))

if bp_test[1] > 0.05:
    print(">> 结果：同方差性成立（方差恒定）。")
else:
    print(">> 结果：检测到异方差性（方差不恒定）。")

# --- 图16：残差与拟合值散点图 ---
plt.figure(figsize=(8, 6))
plt.scatter(model.fittedvalues, residuals, color=colors[1], s=80, alpha=0.8, edgecolor='white')
plt.axhline(0, color='black', linestyle='--', linewidth=1)
plt.title('同方差性检验：残差 vs 拟合值', fontsize=14, fontweight='bold')
plt.xlabel('拟合值')
plt.ylabel('残差')
plt.grid(True, linestyle=':', alpha=0.3)

# 添加趋势线
sns.regplot(x=model.fittedvalues, y=residuals, scatter=False, ci=False, lowess=True, 
            line_kws={'color': 'red', 'lw': 1, 'alpha': 0.8})

plt.savefig('Veri_Fig16_Heteroscedasticity.png')
print("已保存: Veri_Fig16_Heteroscedasticity.png")

# ==========================================
# 检验3：自相关性（Durbin-Watson检验）
# 假设：残差不应与自身相关（时间序列）
# ==========================================
print("\n[检验3：自相关性检验]")
dw_stat = durbin_watson(residuals)
print(f"Durbin-Watson统计量: {dw_stat:.4f}")
if 1.5 < dw_stat < 2.5:
    print(">> 结果：无显著自相关（值接近2）。")
else:
    print(">> 结果：检测到潜在自相关性。")

# --- 图17：自相关图（ACF） ---
from statsmodels.graphics.tsaplots import plot_acf
fig, ax = plt.subplots(figsize=(8, 5))
plot_acf(residuals, lags=len(residuals)-1, ax=ax, color=colors[2], vlines_kwargs={"colors": colors[2]})
ax.set_title('残差自相关函数（ACF）', fontsize=14, fontweight='bold')
plt.savefig('Veri_Fig17_Autocorrelation.png')
print("已保存: Veri_Fig17_Autocorrelation.png")

# ==========================================
# 检验4：多重共线性（VIF检验）
# 假设：预测变量不应高度相关
# ==========================================
print("\n[检验4：多重共线性检验]")
vif_data = pd.DataFrame()
vif_data["特征"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
print(vif_data)

# --- 图18：VIF柱状图 ---
plt.figure(figsize=(8, 5))
# 过滤掉常数项
plot_vif = vif_data[vif_data['特征'] != 'const']
bars = plt.bar(plot_vif['特征'], plot_vif['VIF'], color=colors[3], alpha=0.8, width=0.5)

plt.axhline(10, color='red', linestyle='--', label='阈值 (VIF=10)')
plt.title('多重共线性检验（方差膨胀因子）', fontsize=14, fontweight='bold')
plt.ylabel('VIF值')
plt.legend()

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}', ha='center', va='bottom', fontweight='bold')

plt.savefig('Veri_Fig18_VIF_Check.png')
print("已保存: Veri_Fig18_VIF_Check.png")

print("\n模型检验完成。")
