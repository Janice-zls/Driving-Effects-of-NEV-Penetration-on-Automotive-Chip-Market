import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import linregress

# ==========================================
# 配置
# ==========================================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
colors = sns.color_palette("deep")

# ==========================================
# 加载数据
# ==========================================
data_path = r'g:\B.比赛\2026统计建模\服务国家芯片战略：新能源汽车渗透率对中国汽车芯片市场的驱动效应实证分析\课程作业：新能源汽车渗透率对中国汽车芯片市场的驱动效应研究\课程报告\数据\精选数据\1.核心分析数据_含销量与市场规模.csv'
df = pd.read_csv(data_path)

# Calculate Chip Market Growth Rate (YoY)
df['Chip_Growth_YoY'] = df['中国汽车芯片市场规模(亿美元)'].pct_change() * 100

# Rename for plotting
df_plot = df.rename(columns={
    '年份': 'Year',
    '渗透率(%)': 'Penetration',
    '中国汽车芯片市场规模(亿美元)': 'Chip Market Size',
    '中国新能源汽车销量(万辆)': 'NEV Sales',
    '同比增长率(%)': 'NEV Sales Growth',
    '中国汽车MCU市场(亿美元)': 'MCU Market',
    '中国汽车IGBT市场(亿元)': 'IGBT Market',
    '单车半导体价值(美元)': 'Per Car Value'
})

print("生成额外图表...")

# ==========================================
# 图3：动态敏感性（增长率分析）
# ==========================================
fig, ax1 = plt.subplots(figsize=(10, 6))

# 过滤掉第一年（NaN增长率）
df_growth = df_plot.dropna(subset=['Chip_Growth_YoY'])

x = df_growth['Year']
w = 0.35

ax1.bar(x - w/2, df_growth['NEV Sales Growth'], width=w, label='新能源汽车销量增长率(%)', color=colors[0], alpha=0.8)
ax1.set_xlabel('年份', fontsize=12)
ax1.set_ylabel('新能源汽车销量增长率(%)', color=colors[0], fontsize=12)
ax1.tick_params(axis='y', labelcolor=colors[0])
ax1.set_ylim(-10, 200) # 调整比例

ax2 = ax1.twinx()
ax2.bar(x + w/2, df_growth['Chip_Growth_YoY'], width=w, label='芯片市场增长率(%)', color=colors[3], alpha=0.8)
ax2.set_ylabel('芯片市场增长率(%)', color=colors[3], fontsize=12)
ax2.tick_params(axis='y', labelcolor=colors[3])
ax2.set_ylim(-10, 50) # 调整比例使柱状图可见

plt.title('动态敏感性：新能源汽车销量与芯片市场增长率对比', fontsize=14, pad=20, fontweight='bold')

# 合并图例
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc='upper left')

plt.tight_layout()
plt.savefig('PhD_Fig3_Growth_Dynamics.png')
print("已保存: PhD_Fig3_Growth_Dynamics.png")

# ==========================================
# 图4：结构相关性热力图
# ==========================================
plt.figure(figsize=(10, 8))

cols_to_corr = ['Penetration', 'Chip Market Size', 'NEV Sales', 'MCU Market', 'IGBT Market', 'Per Car Value']
corr_mat = df_plot[cols_to_corr].corr()

mask = np.triu(np.ones_like(corr_mat, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)

sns.heatmap(corr_mat, mask=mask, cmap=cmap, vmax=1, center=0,
            square=True, linewidths=.5, cbar_kws={"shrink": .5},
            annot=True, fmt=".2f", annot_kws={"size": 10})

plt.title('行业指标结构相关性矩阵', fontsize=14, pad=20, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('PhD_Fig4_Correlation_Heatmap.png')
print("已保存: PhD_Fig4_Correlation_Heatmap.png")

# ==========================================
# 图5：Bootstrap回归（可视化不确定性）
# ==========================================
plt.figure(figsize=(10, 6))

# 原始数据
plt.scatter(df_plot['Penetration'], df_plot['Chip Market Size'], color='black', zorder=5, label='观测数据', s=80)

# Bootstrap重抽样
n_bootstraps = 200
x_range = np.linspace(df_plot['Penetration'].min(), df_plot['Penetration'].max(), 50)

np.random.seed(42)
for _ in range(n_bootstraps):
    # 有放回重抽样
    sample_indices = np.random.choice(len(df_plot), len(df_plot), replace=True)
    sample_x = df_plot['Penetration'].iloc[sample_indices]
    sample_y = df_plot['Chip Market Size'].iloc[sample_indices]
    
    # 拟合直线
    slope, intercept, _, _, _ = linregress(sample_x, sample_y)
    y_pred = slope * x_range + intercept
    
    # 绘制淡色线
    plt.plot(x_range, y_pred, color=colors[1], alpha=0.05, linewidth=1)

# 绘制平均线
slope_mean, intercept_mean, _, _, _ = linregress(df_plot['Penetration'], df_plot['Chip Market Size'])
plt.plot(x_range, slope_mean * x_range + intercept_mean, color='red', linewidth=2, linestyle='--', label='平均回归线')

plt.title('Bootstrap回归稳定性分析（n=200）', fontsize=14, pad=20, fontweight='bold')
plt.xlabel('渗透率 (%)', fontsize=12)
plt.ylabel('市场规模（亿美元）', fontsize=12)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

# 注释
plt.text(0.05, 0.9, "淡色线代表\nBootstrap重抽样结果，\n可视化参数不确定性。", 
         transform=plt.gca().transAxes, fontsize=10, bbox=dict(fc="white", alpha=0.9))

plt.tight_layout()
plt.savefig('PhD_Fig5_Bootstrap_Uncertainty.png')
print("已保存: PhD_Fig5_Bootstrap_Uncertainty.png")

# ==========================================
# 图6：3D演化轨迹
# ==========================================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 数据
xs = df_plot['Year']
ys = df_plot['Penetration']
zs = df_plot['Chip Market Size']

# 绘制线
ax.plot(xs, ys, zs, color=colors[4], linewidth=2, label='演化路径')

# 绘制点
p = ax.scatter(xs, ys, zs, c=zs, cmap='viridis', s=100, depthshade=True)

# 投影（阴影）
ax.plot(xs, zs, 'r--', zdir='y', zs=ys.max()*1.1, alpha=0.3) # X-Z平面投影
ax.plot(ys, zs, 'g--', zdir='x', zs=xs.min(), alpha=0.3)     # Y-Z平面投影
ax.plot(xs, ys, 'b--', zdir='z', zs=zs.min()*0.9, alpha=0.3) # X-Y平面投影

# 标签
ax.set_xlabel('年份', labelpad=10, fontsize=11)
ax.set_ylabel('渗透率 (%)', labelpad=10, fontsize=11)
ax.set_zlabel('市场规模（亿美元）', labelpad=10, fontsize=11)

ax.set_title('产业增长3D演化轨迹', fontsize=14, fontweight='bold')

# 颜色条
cbar = fig.colorbar(p, ax=ax, shrink=0.5, aspect=10)
cbar.set_label('市场规模刻度')

plt.savefig('PhD_Fig6_3D_Evolution.png')
print("已保存: PhD_Fig6_3D_Evolution.png")

print("所有额外图表已生成。")
