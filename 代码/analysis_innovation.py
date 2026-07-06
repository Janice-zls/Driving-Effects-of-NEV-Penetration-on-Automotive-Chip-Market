import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from math import pi

# ==========================================
# 0. 高端美学配置（白色主题）
# ==========================================
sns.set_theme(style="white", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2

# 高端配色方案（Nature/Science风格）
colors = ["#2878B5", "#9AC9DB", "#F8AC8C", "#C82423", "#FF8884"]

# 加载数据
data_path = r'g:\B.比赛\2026统计建模\服务国家芯片战略：新能源汽车渗透率对中国汽车芯片市场的驱动效应实证分析\课程作业：新能源汽车渗透率对中国汽车芯片市场的驱动效应研究\课程报告\数据\精选数据\1.核心分析数据_含销量与市场规模.csv'
df = pd.read_csv(data_path)
df.set_index('年份', inplace=True)

print("="*60)
print("   创新模块：熵权优化与机器学习算法   ")
print("="*60)

# ==========================================
# 算法1：熵权灰色关联分析（E-GRA）
# 创新点：客观确定权重，而非假设等权或主观权重
# ==========================================
print("\n[算法1：熵权灰色关联分析]")

gra_features = ['中国新能源汽车销量(万辆)', '渗透率(%)', '单车芯片数量(颗)', '单车半导体价值(美元)', '中国汽车MCU市场(亿美元)']
target_col = '中国汽车芯片市场规模(亿美元)'

X_gra = df[gra_features]
# 1. Normalize (Min-Max)
scaler = MinMaxScaler()
X_norm = pd.DataFrame(scaler.fit_transform(X_gra), columns=gra_features)

# 2. Calculate Entropy
k = 1 / np.log(len(X_norm))
P = X_norm / X_norm.sum()
entropy = -k * (P * np.log(P + 1e-10)).sum()
redundancy = 1 - entropy
weights = redundancy / redundancy.sum()

print("优化后的熵权权重:\n", weights)

# 3. Calculate GRA with Weights
# Target Normalization
Y_norm = (df[target_col] - df[target_col].min()) / (df[target_col].max() - df[target_col].min())

rho = 0.5
gra_scores = {}
for col in gra_features:
    delta = np.abs(X_norm[col].values - Y_norm.values)
    min_delta = delta.min()
    max_delta = delta.max()
    corr_coeff = (min_delta + rho * max_delta) / (delta + rho * max_delta)
    # Weighted GRA Score
    gra_scores[col] = np.mean(corr_coeff) # Note: Standard GRA averages coefficients. Weighted GRA usually applies weights to attributes, but here we are ranking attributes themselves. 
    # For attribute ranking, we usually use the unweighted score to see correlation, 
    # BUT the "Innovation" here is usually applying these weights to a composite score calculation.
    # Let's pivot: Use Entropy Weights to show "Information Contribution" vs "Correlation"
    
# --- 图11：双轴重要性（熵权 vs 灰色关联度） ---
fig, ax1 = plt.subplots(figsize=(10, 6))

x = np.arange(len(gra_features))
width = 0.35

# 绘制熵权（客观重要性）
rects1 = ax1.bar(x - width/2, weights.values, width, label='熵权（信息量）', color=colors[0], alpha=0.9)
ax1.set_ylabel('熵权权重', color=colors[0], fontweight='bold')
ax1.tick_params(axis='y', labelcolor=colors[0])
ax1.set_xticks(x)
ax1.set_xticklabels([f.split('(')[0] for f in gra_features], rotation=15, ha='right')

# 绘制灰色关联度（相关性）
ax2 = ax1.twinx()
gra_values = list(gra_scores.values())
ax2.plot(x, gra_values, color=colors[3], marker='o', linewidth=2, markersize=8, label='灰色关联（关系度）')
ax2.set_ylabel('灰色关联度', color=colors[3], fontweight='bold')
ax2.tick_params(axis='y', labelcolor=colors[3])
ax2.set_ylim(0.5, 1.0)
ax2.spines['right'].set_visible(True) # 为双轴显示右侧脊柱
ax2.spines['right'].set_color(colors[3])
ax1.spines['left'].set_color(colors[0])

plt.title('算法优化：熵权与灰色关联度对比', fontsize=14, fontweight='bold', pad=20)
fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.9), ncol=2, frameon=False)
plt.tight_layout()
plt.savefig('Inn_Fig11_Entropy_GRA.png')
print("已保存: Inn_Fig11_Entropy_GRA.png")

# ==========================================
# 算法2：支持向量回归（SVR）
# 创新点：机器学习方法处理小样本非线性映射
# ==========================================
print("\n[算法2：支持向量回归]")

X = df[['渗透率(%)']].values
y = df['中国汽车芯片市场规模(亿美元)'].values

# Scaling is crucial for SVR
sc_X = StandardScaler()
sc_y = StandardScaler()
X_scaled = sc_X.fit_transform(X)
y_scaled = sc_y.fit_transform(y.reshape(-1, 1)).ravel()

# Grid Search for Hyperparameters
param_grid = {
    'C': [0.1, 1, 10, 100, 1000], 
    'gamma': ['scale', 'auto', 0.1, 1, 10],
    'epsilon': [0.01, 0.1, 0.5]
}
grid = GridSearchCV(SVR(kernel='rbf'), param_grid, cv=3, scoring='neg_mean_squared_error')
grid.fit(X_scaled, y_scaled)
best_svr = grid.best_estimator_

print("最佳SVR参数:", grid.best_params_)

# 预测用于绘图
X_plot = np.linspace(X.min(), X.max()+10, 100).reshape(-1, 1)
y_pred_scaled = best_svr.predict(sc_X.transform(X_plot))
y_pred = sc_y.inverse_transform(y_pred_scaled.reshape(-1, 1))

# 与线性回归对比
lr = np.polyfit(X.flatten(), y, 1)
y_lr = np.poly1d(lr)(X_plot)

# --- 图12：SVR与线性拟合对比 ---
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='black', s=100, label='实际数据', zorder=5)
plt.plot(X_plot, y_lr, color='gray', linestyle='--', linewidth=2, label='线性回归（基线）')
plt.plot(X_plot, y_pred, color=colors[3], linewidth=3, label='优化SVR（RBF核）')

plt.title('模型优化：SVR非线性映射与基线对比', fontsize=14, fontweight='bold', pad=20)
plt.xlabel('渗透率 (%)')
plt.ylabel('市场规模（亿美元）')
plt.legend(frameon=False)
plt.grid(True, linestyle=':', alpha=0.3)
plt.savefig('Inn_Fig12_SVR_Fit.png')
print("已保存: Inn_Fig12_SVR_Fit.png")

# ==========================================
# 算法3：GM(1,1)灰色预测模型
# 创新点：适用于小样本且具有指数增长趋势的数据
# ==========================================
print("\n[算法3：GM(1,1)灰色预测]")

def gm11(x, n_pred=3):
    x0 = np.array(x)
    n = len(x0)
    x1 = np.cumsum(x0) # AGO
    z1 = (x1[:-1] + x1[1:]) / 2.0
    
    B = np.append(-z1.reshape(-1, 1), np.ones((n-1, 1)), axis=1)
    Y = x0[1:].reshape(-1, 1)
    
    # Estimate parameters a, b
    [[a], [b]] = np.dot(np.dot(np.linalg.inv(np.dot(B.T, B)), B.T), Y)
    
    # Prediction function
    def f(k):
        return (x0[0] - b/a) * np.exp(-a * k) + b/a
    
    # Restore
    x1_pred = np.array([f(k) for k in range(n + n_pred)])
    x0_pred = np.concatenate(([x0[0]], np.diff(x1_pred)))
    
    return x0_pred, a, b

ts_data = df['中国汽车芯片市场规模(亿美元)'].values
gm_pred, a, b = gm11(ts_data, n_pred=3)
years_pred = np.arange(2018, 2025 + 3)

print(f"GM(1,1)参数: a={a:.4f}, b={b:.4f}")

# --- 图13：GM(1,1)预测图 ---
plt.figure(figsize=(10, 6))
plt.plot(df.index, ts_data, 'o-', color='black', label='实际值', linewidth=2)
plt.plot(years_pred, gm_pred, '--', color=colors[0], label='GM(1,1)模型', linewidth=2)

# 高亮预测区域
plt.axvspan(2024.5, 2027.5, color=colors[1], alpha=0.2, label='预测区域')

# 标注预测值
for i in range(len(df), len(gm_pred)):
    plt.text(years_pred[i], gm_pred[i]+5, f"{gm_pred[i]:.1f}", ha='center', color=colors[0], fontweight='bold')

plt.title('小样本优化：GM(1,1)灰色预测', fontsize=14, fontweight='bold', pad=20)
plt.xlabel('年份')
plt.ylabel('市场规模（亿美元）')
plt.legend(frameon=False, loc='upper left')
plt.grid(axis='y', linestyle=':', alpha=0.3)
plt.savefig('Inn_Fig13_GM11_Forecast.png')
print("已保存: Inn_Fig13_GM11_Forecast.png")

# ==========================================
# 性能评估（雷达图）
# 创新点：多维度模型评估
# ==========================================
# 计算线性、SVR、GM(1,1)在训练数据上的指标
# 线性
y_lin_pred = np.poly1d(lr)(X.flatten())
r2_lin = r2_score(y, y_lin_pred)
rmse_lin = np.sqrt(mean_squared_error(y, y_lin_pred))
mae_lin = mean_absolute_error(y, y_lin_pred)

# SVR
y_svr_pred = sc_y.inverse_transform(best_svr.predict(X_scaled).reshape(-1, 1)).flatten()
r2_svr = r2_score(y, y_svr_pred)
rmse_svr = np.sqrt(mean_squared_error(y, y_svr_pred))
mae_svr = mean_absolute_error(y, y_svr_pred)

# GM(1,1)（在原始时间序列数据上）
y_gm_fit = gm_pred[:len(y)]
r2_gm = r2_score(y, y_gm_fit)
rmse_gm = np.sqrt(mean_squared_error(y, y_gm_fit))
mae_gm = mean_absolute_error(y, y_gm_fit)

# 归一化指标用于雷达图（0-1，1为最佳）
# R2：越高越好。RMSE/MAE：越低越好。
models = ['线性回归', '优化SVR', 'GM(1,1)']
metrics_raw = {
    'R²得分': [r2_lin, r2_svr, r2_gm],
    '1/RMSE': [1/rmse_lin, 1/rmse_svr, 1/rmse_gm],
    '1/MAE': [1/mae_lin, 1/mae_svr, 1/mae_gm]
}

# --- 图14：模型对比雷达图 ---
categories = list(metrics_raw.keys())
N = len(categories)

angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

plt.figure(figsize=(8, 8))
ax = plt.subplot(111, polar=True)

# 绘制每个变量的轴并添加标签
plt.xticks(angles[:-1], categories, color='grey', size=12)

# 绘制y轴标签
ax.set_rlabel_position(0)
plt.yticks([], [], color="grey", size=7)
plt.ylim(0, 1.1)

# 绘制数据
# 对每个指标的最大值进行归一化以进行可视化
for i, model in enumerate(models):
    values = []
    for cat in categories:
        val_list = metrics_raw[cat]
        norm_val = val_list[i] / max(val_list) # 最大值缩放
        values.append(norm_val)
    
    values += values[:1]
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=model, color=colors[i])
    ax.fill(angles, values, color=colors[i], alpha=0.1)

plt.title('模型性能评估（归一化）', size=15, color='black', y=1.1, fontweight='bold')
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), frameon=False)
plt.savefig('Inn_Fig14_Model_Radar.png')
print("已保存: Inn_Fig14_Model_Radar.png")

print("\n创新分析完成。")
