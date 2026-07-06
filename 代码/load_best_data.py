import pandas as pd
import os

# Define the path to the most complete dataset
best_file_path = r'g:\A.lsit\05.xiaojia\课程作业\数据\半导体产业统计分析完整数据集_回归分析核心数据.csv'

# Check if file exists
if os.path.exists(best_file_path):
    # Load the dataset
    df = pd.read_csv(best_file_path)
    
    print("Successfully loaded the most complete dataset:")
    print(best_file_path)
    print("\nDataset Info:")
    print(df.info())
    print("\nFirst 5 rows:")
    print(df.head().to_string())
    
    # Basic data quality check
    print("\nMissing values per column:")
    print(df.isnull().sum())
else:
    print(f"File not found: {best_file_path}")
