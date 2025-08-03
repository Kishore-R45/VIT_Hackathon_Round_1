import pandas as pd

# -------- INSECT FUSION -------- #
# Load insect data
insect_yolo_df = pd.read_csv("insect_presence_labels.csv")               # filename, label
insect_tabnet_df = pd.read_csv("crop_insect_characteristics.csv")        # filename, q1..., label

# Rename and select relevant columns
insect_yolo_df = insect_yolo_df.rename(columns={"label": "yolo_pred"})
insect_tabnet_df = insect_tabnet_df.rename(columns={"label": "tabnet_pred"})
insect_tabnet_df = insect_tabnet_df[["filename", "tabnet_pred"]]

# Merge predictions
insect_merged = pd.merge(insect_yolo_df, insect_tabnet_df, on="filename", how="inner")

# -------- DISEASE FUSION -------- #
# Load disease data
disease_yolo_df = pd.read_csv("disease_presence_labels.csv")             # filename, label
disease_tabnet_df = pd.read_csv("crop_disease_characteristics.csv")      # filename, q1..., label

# Rename and select relevant columns
disease_yolo_df = disease_yolo_df.rename(columns={"label": "yolo_pred"})
disease_tabnet_df = disease_tabnet_df.rename(columns={"label": "tabnet_pred"})
disease_tabnet_df = disease_tabnet_df[["filename", "tabnet_pred"]]

# Merge predictions
disease_merged = pd.merge(disease_yolo_df, disease_tabnet_df, on="filename", how="inner")

# -------- FINAL OUTPUT -------- #
print("\n🪲 CROP INSECT PREDICTIONS")
for _, row in insect_merged.iterrows():
    filename = row["filename"]
    yolo = row["yolo_pred"]
    tabnet = row["tabnet_pred"]

    if yolo == 1 or tabnet == 1:
        print(f"{filename}: ✅ Crop insect present")
    else:
        print(f"{filename}: ❌ Crop insect NOT present")

print("\n🦠 CROP DISEASE PREDICTIONS")
for _, row in disease_merged.iterrows():
    filename = row["filename"]
    yolo = row["yolo_pred"]
    tabnet = row["tabnet_pred"]

    if yolo == 1 or tabnet == 1:
        print(f"{filename}: ✅ Crop disease present")
    else:
        print(f"{filename}: ❌ Crop disease NOT present")
