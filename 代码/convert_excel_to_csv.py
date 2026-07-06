import os
import pandas as pd

source_dir = r'g:\A.lsit\05.xiaojia\课程作业\数据'

if not os.path.exists(source_dir):
    print(f"Directory not found: {source_dir}")
    exit(1)

files = [f for f in os.listdir(source_dir) if f.endswith('.xlsx')]
print(f"Found {len(files)} Excel files.")

for file in files:
    file_path = os.path.join(source_dir, file)
    print(f"Processing {file}...")
    
    try:
        # Read all sheets
        xls = pd.ExcelFile(file_path)
        
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            
            # Construct CSV filename
            if len(xls.sheet_names) > 1:
                csv_filename = f"{os.path.splitext(file)[0]}_{sheet_name}.csv"
            else:
                csv_filename = f"{os.path.splitext(file)[0]}.csv"
                
            csv_path = os.path.join(source_dir, csv_filename)
            df.to_csv(csv_path, index=False, encoding='utf-8-sig') # utf-8-sig for Excel compatibility
            print(f"  Saved {csv_filename}")
            
    except Exception as e:
        print(f"  Error converting {file}: {e}")

print("Done.")
