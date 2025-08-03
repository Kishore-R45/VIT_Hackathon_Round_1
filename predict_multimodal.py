import os
import pandas as pd
import json
from ultralytics import YOLO
from pytorch_tabnet.tab_model import TabNetClassifier
from category_encoders import OrdinalEncoder

# === FILE PATHS ===
BASE_DIR = "vit_hackathon_final"
IMAGE_DIR = os.path.join(BASE_DIR, "test_images")
QUESTIONS_CSV = os.path.join(BASE_DIR, "test_questions.csv")
OUTPUT_JSON = os.path.join(BASE_DIR, "multimodal_results.json")

# === Load YOLO Models ===
disease_yolo = YOLO(os.path.join(BASE_DIR, "disease_model_final2/weights/best.pt"))
insect_yolo = YOLO(os.path.join(BASE_DIR, "insect_model_final/weights/best.pt"))

# === Load TabNet Models ===
disease_tabnet = TabNetClassifier()
disease_tabnet.load_model(os.path.join(BASE_DIR, "tabnet_crop_disease_model.zip"))

insect_tabnet = TabNetClassifier()
insect_tabnet.load_model(os.path.join(BASE_DIR, "tabnet_crop_insect_model.zip"))

# === Load and Prepare Input CSV ===
df = pd.read_csv(QUESTIONS_CSV)
df.columns = df.columns.str.strip()

# Make sure the column exists
if "question_text" not in df.columns or "question_id" not in df.columns:
    raise ValueError("CSV must contain 'question_id' and 'question_text' columns")

X = df[["question_text"]]

# === Encode Inputs ===
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)
X_encoded = pd.DataFrame(X_encoded, columns=["encoded_question"])

# === TabNet Predictions ===
tabnet_disease_preds = disease_tabnet.predict(X_encoded)
tabnet_insect_preds = insect_tabnet.predict(X_encoded)

# === Helper: YOLO Prediction ===
def yolo_result(model, image_path):
    if not os.path.exists(image_path):
        print(f"⚠️ Image not found: {image_path}")
        return False
    result = model(image_path, verbose=False)[0]
    return len(result.boxes) > 0

# === Fusion and Final Decision ===
results = []

for i, row in df.iterrows():
    img_name = f"{row['question_id']}.jpg"
    img_path = os.path.join(IMAGE_DIR, img_name)

    # YOLO
    disease_yolo_result = yolo_result(disease_yolo, img_path)
    insect_yolo_result = yolo_result(insect_yolo, img_path)

    # TabNet
    disease_tabnet_result = int(tabnet_disease_preds[i])
    insect_tabnet_result = int(tabnet_insect_preds[i])

    # Fusion Logic
    disease_final = disease_yolo_result or disease_tabnet_result
    insect_final = insect_yolo_result or insect_tabnet_result

    results.append({
        "question_id": int(row["question_id"]),
        "question": row["question_text"],
        "disease_detected": bool(disease_final),
        "insect_detected": bool(insect_final),
        "decision": "Action Required" if disease_final or insect_final else "No Issue",
        "justification": {
            "yolo_disease": disease_yolo_result,
            "tabnet_disease": bool(disease_tabnet_result),
            "yolo_insect": insect_yolo_result,
            "tabnet_insect": bool(insect_tabnet_result)
        }
    })

# === Save to JSON ===
with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=4)

print(f"✅ Multimodal prediction complete. Results saved to '{OUTPUT_JSON}'")
