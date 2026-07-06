import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage
from statsmodels.tsa.holtwinters import Holt
import matplotlib.gridspec as gridspec

# ==========================================
# 配置：研究生报告样式
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Times New Roman', 'Arial'] 
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
sns.set_context("paper", font_scale=1.4)
colors = sns.color_palette("viridis", 6)

# 加载数据
data_path = r'g:\B.比赛\2026统计建模\服务国家芯片战略：新能源汽车渗透率对中国汽车芯片市场的驱动效应实证分析\课程作业：新能源汽车渗透率对中国汽车芯片市场的驱动效应研究\课程报告\数据\精选数据\1.核心分析数据_含销量与市场规模.csv'
df = pd.read_csv(data_path)
df.set_index('年份', inplace=True)

print("="*60)
print("   Graduate Report Expansion: Advanced Multivariate Analysis   ")
print("="*60)

# ==========================================
# 方法1：主成分分析（PCA）
# 目标：从多个指标构建"市场景气指数"
# ==========================================
print("\n[方法1：主成分分析]")
pca_vars = ['中国新能源汽车销量(万辆)', '渗透率(%)', '单车芯片数量(颗)', '单车半导体价值(美元)']
X = df[pca_vars]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()
pca_components = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_

print("方差解释比例:", explained_variance)
print(f">> 第一主成分解释了总信息的 {explained_variance[0]*100:.2f}%。")

# --- 图7：PCA双标图（载荷图） ---
plt.figure(figsize=(10, 8))
# 绘制样本点
plt.scatter(pca_components[:, 0], pca_components[:, 1], c='gray', alpha=0.5)
for i, txt in enumerate(df.index):
    plt.annotate(txt, (pca_components[i, 0], pca_components[i, 1]), fontsize=12, fontweight='bold')

# 绘制特征向量
feature_vectors = pca.components_.T
for i, v in enumerate(feature_vectors):
    plt.arrow(0, 0, v[0]*3, v[1]*3, color=colors[3], alpha=0.9, width=0.05, head_width=0.15)
    plt.text(v[0]*3.5, v[1]*3.5, pca_vars[i].split('(')[0], color='darkred', fontsize=12, fontweight='bold')

plt.xlabel(f'第一主成分 ({explained_variance[0]*100:.1f}%)')
plt.ylabel(f'第二主成分 ({explained_variance[1]*100:.1f}%)')
plt.title('PCA双标图：多元驱动结构分析', fontsize=16, fontweight='bold', pad=20)
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('Grad_Fig7_PCA_Biplot.png')
print("已保存: Grad_Fig7_PCA_Biplot.png")

# ==========================================
# 方法2：层次聚类分析
# 目标：阶段划分（如起步期与爆发期）
# ==========================================
print("\n[方法2：聚类分析]")
# 使用Ward方法
Z = linkage(X_scaled, 'ward')

# --- 图8：树状图 ---
plt.figure(figsize=(10, 6))
dendrogram(Z, labels=df.index, leaf_rotation=0, leaf_font_size=12, color_threshold=2)
plt.title('发展阶段层次聚类树状图', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('年份')
plt.ylabel('欧氏距离（Ward连接）')
plt.axhline(y=2, c='red', lw=1, linestyle='--')
plt.text(0.5, 2.1, '阶段分界', color='red', transform=plt.gca().get_yaxis_transform())
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.savefig('Grad_Fig8_Cluster_Dendrogram.png')
print("已保存: Grad_Fig8_Cluster_Dendrogram.png")

# ==========================================
# 方法3：灰色关联分析（GRA）
# 目标：按对芯片市场规模的影响程度排序因素
# ==========================================
print("\n[方法3：灰色关联分析]")
def gra(df, target_col, feature_cols, rho=0.5):
    # Normalize (Min-Max)
    df_norm = (df - df.min()) / (df.max() - df.min())
    
    target = df_norm[target_col]
    features = df_norm[feature_cols]
    
    # Calculate correlation coeff for each point
    correlations = pd.DataFrame()
    for col in feature_cols:
        delta = (features[col] - target).abs()
        min_delta = delta.min().min() # Global min
        max_delta = delta.max().max() # Global max
        
        # Grey correlation coefficient formula
        coeff = (min_delta + rho * max_delta) / (delta + rho * max_delta)
        correlations[col] = coeff
        
    # Mean correlation (Grey Relational Grade)
    return correlations.mean().sort_values(ascending=False)

gra_features = ['中国新能源汽车销量(万辆)', '渗透率(%)', '单车芯片数量(颗)', '单车半导体价值(美元)', '中国汽车MCU市场(亿美元)']
gra_target = '中国汽车芯片市场规模(亿美元)'
gra_rank = gra(df, gra_target, gra_features)

print("灰色关联度:\n", gra_rank)

# --- 图9：GRA排序图 ---
plt.figure(figsize=(10, 6))
bars = plt.barh(gra_rank.index, gra_rank.values, color=colors)
plt.xlabel('灰色关联度（影响得分）')
plt.title('灰色关联分析：因素重要性排序', fontsize=16, fontweight='bold', pad=20)
plt.xlim(0.4, 1.0) # 放大以便更好显示
plt.grid(axis='x', linestyle=':', alpha=0.6)

# 添加数值标签
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width:.3f}', 
             va='center', fontweight='bold', color='black')

plt.tight_layout()
plt.savefig('Grad_Fig9_GRA_Ranking.png')
print("已保存: Grad_Fig9_GRA_Ranking.png")

# ==========================================
# 方法4：时间序列预测（Holt线性趋势法）
# 目标：使用指数平滑法预测未来3年
# ==========================================
print("\n[方法4：时间序列预测]")
ts_data = df['中国汽车芯片市场规模(亿美元)'].astype(float)
model_ts = Holt(ts_data).fit(optimized=True)
forecast = model_ts.forecast(3)
forecast.index = [2025, 2026, 2027]

print("2025-2027年预测:", forecast)

# --- 图10：预测图 ---
plt.figure(figsize=(10, 6))
plt.plot(ts_data.index, ts_data, marker='o', markersize=8, label='历史数据', color='#2C3E50', linewidth=2)
plt.plot(forecast.index, forecast, marker='^', markersize=8, label='Holt线性预测', color='#E74C3C', linestyle='--', linewidth=2)

# 填充区域
plt.fill_between(ts_data.index, ts_data, color='#2C3E50', alpha=0.1)

# 标注数值
for x, y in zip(forecast.index, forecast):
    plt.text(x, y+5, f"{y:.1f}", ha='center', color='#E74C3C', fontweight='bold')

plt.title('基于Holt线性趋势的市场规模预测（2025-2027）', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('年份')
plt.ylabel('市场规模（亿美元）')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.5)
plt.xticks(list(ts_data.index) + list(forecast.index)) # 显示所有年份

plt.savefig('Grad_Fig10_TimeSeries_Forecast.png')
print("已保存: Grad_Fig10_TimeSeries_Forecast.png")

print("\n所有研究生级别分析图表已生成。")
