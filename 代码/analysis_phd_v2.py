import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 0. 博士级美学配置
# ==========================================
# 设置通用样式
sns.set_theme(style="ticks", context="paper", font_scale=1.2)

# 字体配置
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Times New Roman'] # 中文支持
plt.rcParams['axes.unicode_minus'] = False 
plt.rcParams['mathtext.fontset'] = 'stix' # 类似LaTeX的数学字体

# 高分辨率
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 专业学术配色
colors = ["#2E86C1", "#E74C3C", "#27AE60", "#F39C12", "#8E44AD"]
sns.set_palette(sns.color_palette(colors))

# ==========================================
# 1. 加载与预处理数据
# ==========================================
data_path = r'g:\B.比赛\2026统计建模\服务国家芯片战略：新能源汽车渗透率对中国汽车芯片市场的驱动效应实证分析\课程作业：新能源汽车渗透率对中国汽车芯片市场的驱动效应研究\课程报告\数据\精选数据\1.核心分析数据_含销量与市场规模.csv'
df = pd.read_csv(data_path)
df.rename(columns={
    '年份': 'Year',
    '渗透率(%)': 'Penetration',
    '中国汽车芯片市场规模(亿美元)': 'MarketSize'
}, inplace=True)

print("="*60)
print("   PhD-Level Empirical Analysis: Multi-Model Comparison   ")
print("="*60)

# ==========================================
# 2. 高级建模：多模型框架
# ==========================================

# --- 模型1：线性回归（基线） ---
# Y = β0 + β1*X + ε
X = df['Penetration']
Y = df['MarketSize']
X_const = sm.add_constant(X)
model_linear = sm.OLS(Y, X_const).fit()

# --- 模型2：二次回归（非线性检验） ---
# Y = β0 + β1*X + β2*X^2 + ε
df['Penetration_Sq'] = df['Penetration'] ** 2
X_quad = sm.add_constant(df[['Penetration', 'Penetration_Sq']])
model_quad = sm.OLS(Y, X_quad).fit()

# --- 模型3：双对数模型（弹性分析） ---
# ln(Y) = β0 + β1*ln(X) + ε
# 解释：X增加1%导致Y增加β1%（弹性）
df['ln_Penetration'] = np.log(df['Penetration'])
df['ln_MarketSize'] = np.log(df['MarketSize'])
X_log = sm.add_constant(df['ln_Penetration'])
model_log = sm.OLS(df['ln_MarketSize'], X_log).fit()

# --- 模型对比表 ---
def get_metrics(model, name, is_log=False):
    # Calculate RMSE on original scale
    if is_log:
        y_pred = np.exp(model.fittedvalues)
        rmse = np.sqrt(mean_squared_error(df['MarketSize'], y_pred))
    else:
        y_pred = model.fittedvalues
        rmse = np.sqrt(mean_squared_error(df['MarketSize'], y_pred))
    
    return {
        'Model': name,
        'R-squared': model.rsquared,
        'Adj. R-squared': model.rsquared_adj,
        'AIC': model.aic,
        'BIC': model.bic,
        'RMSE': rmse,
        'F-statistic': model.fvalue,
        'P-value (Model)': model.f_pvalue
    }

metrics = []
metrics.append(get_metrics(model_linear, "Model 1: Linear"))
metrics.append(get_metrics(model_quad, "Model 2: Quadratic (Poly)"))
metrics.append(get_metrics(model_log, "Model 3: Log-Log (Elasticity)", is_log=True))

results_df = pd.DataFrame(metrics)
print("\n[表1：模型对比结果]")
print(results_df.round(4).to_string(index=False))

best_model_name = results_df.sort_values('AIC').iloc[0]['Model']
print(f"\n>> 基于AIC（赤池信息准则），最佳模型为：{best_model_name}")

# ==========================================
# 3. 高质量可视化
# ==========================================

# --- 图1：多模型拟合对比 ---
fig, ax = plt.subplots(figsize=(10, 6))

# 散点
ax.scatter(df['Penetration'], df['MarketSize'], color='black', s=80, alpha=0.7, label='观测数据', zorder=5)

# 生成平滑曲线用于绘图
x_range = np.linspace(df['Penetration'].min() * 0.9, df['Penetration'].max() * 1.1, 100)

# 线性拟合
y_linear = model_linear.params['const'] + model_linear.params['Penetration'] * x_range
ax.plot(x_range, y_linear, color=colors[0], linestyle='--', linewidth=2, label=f'线性 ($R^2={model_linear.rsquared:.2f}$)')

# 二次拟合
y_quad = model_quad.params['const'] + model_quad.params['Penetration'] * x_range + model_quad.params['Penetration_Sq'] * (x_range**2)
ax.plot(x_range, y_quad, color=colors[1], linestyle='-', linewidth=2, label=f'二次 ($R^2={model_quad.rsquared:.2f}$)')

# 对数拟合
y_log = np.exp(model_log.params['const'] + model_log.params['ln_Penetration'] * np.log(x_range))
ax.plot(x_range, y_log, color=colors[2], linestyle='-.', linewidth=2, label=f'双对数 ($R^2={model_log.rsquared:.2f}$)')

# 格式化
ax.set_title('市场规模驱动因素对比分析', fontsize=16, pad=20, fontweight='bold')
ax.set_xlabel('新能源汽车渗透率 (%)', fontsize=12)
ax.set_ylabel('汽车芯片市场规模（亿美元）', fontsize=12)
ax.legend(frameon=True, fontsize=10, loc='lower right')
ax.grid(True, linestyle=':', alpha=0.6)
sns.despine()

# 为最佳模型添加方程注释（假设是二次或线性）
if "Quadratic" in best_model_name:
    eq_text = f"$Y = {model_quad.params['const']:.1f} + {model_quad.params['Penetration']:.2f}X + {model_quad.params['Penetration_Sq']:.4f}X^2$"
elif "Linear" in best_model_name:
    eq_text = f"$Y = {model_linear.params['const']:.1f} + {model_linear.params['Penetration']:.2f}X$"
else:
    eq_text = f"$\ln(Y) = {model_log.params['const']:.2f} + {model_log.params['ln_Penetration']:.2f}\ln(X)$"

ax.text(0.05, 0.95, f"最佳拟合模型:\n{eq_text}", transform=ax.transAxes, 
        fontsize=12, verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

plt.savefig('PhD_Fig1_Model_Comparison.png', bbox_inches='tight')
print("已保存: PhD_Fig1_Model_Comparison.png")

# --- 图2：弹性与残差诊断面板（2x2） ---
fig = plt.figure(figsize=(12, 10))
gs = fig.add_gridspec(2, 2)

# 子图1：弹性分析（双对数视图）
ax1 = fig.add_subplot(gs[0, 0])
sns.regplot(x='ln_Penetration', y='ln_MarketSize', data=df, ax=ax1, color=colors[2], scatter_kws={'s':80}, line_kws={'linewidth':2})
ax1.set_title('弹性分析（双对数尺度）', fontsize=12, fontweight='bold')
ax1.set_xlabel('ln(渗透率)')
ax1.set_ylabel('ln(市场规模)')
elasticity = model_log.params['ln_Penetration']
ax1.text(0.05, 0.85, f"弹性系数 $\epsilon = {elasticity:.3f}$\n(X增加1% $\to$ Y增加{elasticity:.2f}%)", 
         transform=ax1.transAxes, fontsize=10, bbox=dict(fc="white", alpha=0.8))

# 子图2：标准化残差
residuals = model_quad.resid if "Quadratic" in best_model_name else model_linear.resid
std_resid = residuals / residuals.std()
ax2 = fig.add_subplot(gs[0, 1])
ax2.axhline(0, color='black', linestyle='--', linewidth=1)
ax2.axhline(2, color='red', linestyle=':', alpha=0.5)
ax2.axhline(-2, color='red', linestyle=':', alpha=0.5)
ax2.scatter(df['Year'], std_resid, s=80, c=colors[3], edgecolors='black')
ax2.set_title('时间序列标准化残差', fontsize=12, fontweight='bold')
ax2.set_ylabel('标准化残差')
ax2.set_xlabel('年份')
ax2.set_ylim(-3, 3)

# 子图3：影响图（库克距离）
ax3 = fig.add_subplot(gs[1, :]) # 占据底部一行
infl = model_linear.get_influence() # 使用线性模型进行标准影响检查
(c, p) = infl.cooks_distance
ax3.stem(df['Year'], c, markerfmt=",", basefmt=" ")
ax3.scatter(df['Year'], c, s=100, color=colors[4])
ax3.set_title("库克距离（异常值/影响点检测）", fontsize=12, fontweight='bold')
ax3.set_ylabel("库克距离")
ax3.set_xlabel('年份')
# 阈值线 4/N
thresh = 4 / len(df)
ax3.axhline(thresh, color='red', linestyle='--', label=f'阈值 (4/n = {thresh:.2f})')
ax3.legend()

plt.tight_layout()
plt.savefig('PhD_Fig2_Diagnostics_Panel.png', bbox_inches='tight')
print("已保存: PhD_Fig2_Diagnostics_Panel.png")

# ==========================================
# 4. 详细文本报告
# ==========================================
print("\n" + "="*30)
print("   弹性与稳健性分析   ")
print("="*30)
print(f"1. 弹性系数: {elasticity:.4f}")
print(f"   解释：当新能源汽车渗透率增加1%时，芯片市场规模增加{elasticity:.4f}%。")
print("   这表明市场对渗透率变化是" + ("弹性(>1)" if elasticity > 1 else "非弹性(<1)") + "的。")

print("\n2. 非线性检验（二次项）:")
poly_pvalue = model_quad.pvalues['Penetration_Sq']
print(f"   二次项系数: {model_quad.params['Penetration_Sq']:.4f}")
print(f"   P值: {poly_pvalue:.4f}")
if poly_pvalue < 0.05:
    print("   >> 检测到显著的非线性（加速/减速）效应。")
else:
    print("   >> 无显著非线性效应。线性关系稳健。")

print("\n" + "="*30)
print("   未来预测（多情景）   ")
print("="*30)
future_pens = [45, 50, 60]
future_df = pd.DataFrame({'Penetration': future_pens, 'Penetration_Sq': np.array(future_pens)**2, 'const': 1.0})

# 使用最佳模型预测（根据AIC选择线性或二次）
if results_df.loc[results_df['Model'].str.contains("Linear"), 'AIC'].values[0] < results_df.loc[results_df['Model'].str.contains("Quadratic"), 'AIC'].values[0]:
    chosen_model = model_linear
    pred_vals = chosen_model.predict(future_df[['const', 'Penetration']])
    model_type = "线性"
else:
    chosen_model = model_quad
    pred_vals = chosen_model.predict(future_df[['const', 'Penetration', 'Penetration_Sq']])
    model_type = "二次"

print(f"使用最佳模型: {model_type}")
for p, val in zip(future_pens, pred_vals):
    print(f"   渗透率 {p}% -> 市场规模: {val:.2f} 亿美元")

print("\n分析完成。博士级分析图表已生成。")
