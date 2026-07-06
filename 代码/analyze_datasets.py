import os
import pandas as pd
from collections import defaultdict

data_dir = r'g:\A.lsit\05.xiaojia\课程作业\数据'
files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

# Group files by potential topic based on keywords
topics = {
    "Regression/Analysis": ["回归", "相关性"],
    "Global Market": ["全球半导体", "WSTS", "Gartner"],
    "EV/Auto Sales": ["新能源", "汽车产销", "销量"],
    "Chip Specific (MCU/IGBT/SiC)": ["MCU", "IGBT", "SiC", "功率", "传感器"],
    "Market Share/Company": ["排名", "份额", "厂商"],
    "Per Car Usage": ["单车", "用量"],
    "Equipment": ["设备"]
}

file_stats = []

print(f"{'File Name':<60} | {'Rows':<5} | {'Cols':<5} | {'Years Range'}")
print("-" * 100)

for f in files:
    path = os.path.join(data_dir, f)
    try:
        df = pd.read_csv(path)
        rows, cols = df.shape
        columns = df.columns.tolist()
        
        # Try to find year column
        years = "N/A"
        year_col = next((c for c in columns if "年" in str(c) or "Year" in str(c) or "Date" in str(c)), None)
        if year_col and not df[year_col].isnull().all():
            try:
                min_year = df[year_col].min()
                max_year = df[year_col].max()
                years = f"{min_year}-{max_year}"
            except:
                pass
        
        print(f"{f[:57]:<60} | {rows:<5} | {cols:<5} | {years}")
        
        file_info = {
            "name": f,
            "rows": rows,
            "cols": cols,
            "columns": columns,
            "years": years
        }
        file_stats.append(file_info)
        
    except Exception as e:
        print(f"{f[:57]:<60} | Error: {e}")

print("\n" + "="*30 + " RECOMMENDATION ANALYSIS " + "="*30)

# Helper to find best in a group
def find_best(keywords):
    candidates = []
    for f in file_stats:
        if any(k in f['name'] for k in keywords):
            candidates.append(f)
    
    if not candidates:
        return None
        
    # Sort by rows (desc) then cols (desc)
    candidates.sort(key=lambda x: (x['rows'], x['cols']), reverse=True)
    return candidates

for topic, keywords in topics.items():
    print(f"\nTopic: {topic}")
    best_files = find_best(keywords)
    if best_files:
        print(f"  Candidates: {len(best_files)}")
        # Print top 3 candidates
        for i, f in enumerate(best_files[:3]):
             print(f"  {i+1}. {f['name']} ({f['rows']} rows, {f['years']})")
    else:
        print("  No files found.")
