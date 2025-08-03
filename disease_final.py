import pandas as pd
import os

# === Load CSVs safely ===
file_path1 = os.path.join(os.path.dirname(__file__), "disease_presence_labels.csv")
file_path2 = os.path.join(os.path.dirname(__file__), "crop_disease_characteristics.csv")

# Make sure header is correctly interpreted
yolo_df = pd.read_csv(file_path1, header=0)
tabnet_df = pd.read_csv(file_path2, header=0)

# Show actual column names to debug
print("YOLO columns:", yolo_df.columns.tolist())
print("TabNet columns:", tabnet_df.columns.tolist())

# === Rename and clean ===
# Expected: YOLO file has ['filename', 'label']
#           TabNet file has ['filename', 'label']
yolo_df = yolo_df.rename(columns={"label": "yolo_pred"})
tabnet_df = tabnet_df.rename(columns={"label": "tabnet_pred"})

# If needed, force column names (if headers are missing or wrong)
if "filename" not in tabnet_df.columns or "tabnet_pred" not in tabnet_df.columns:
    tabnet_df.columns = ["filename", "tabnet_pred"]

# Same for YOLO
if "filename" not in yolo_df.columns or "yolo_pred" not in yolo_df.columns:
    yolo_df.columns = ["filename", "yolo_pred"]

# Now filter only needed columns
tabnet_df = tabnet_df[["filename", "tabnet_pred"]]
yolo_df = yolo_df[["filename", "yolo_pred"]]

# === Merge and Output ===
merged = pd.merge(yolo_df, tabnet_df, on="filename", how="inner")

for _, row in merged.iterrows():
    filename = row["filename"]
    yolo = row["yolo_pred"]
    tabnet = row["tabnet_pred"]

    if yolo == 1 or tabnet == 1:
        print(f"{filename}: disease present")
    else:
        print(f"{filename}: disease NOT present")
