import csv
import os
from datetime import datetime

def save_prediction_log(filename, class_name, confidence, heatmap_path):
    try:
        os.makedirs("history", exist_ok=True)
        filepath = os.path.join("history", "predictions.csv")
        file_exists = os.path.isfile(filepath)

        with open(filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "filename", "class", "confidence", "heatmap_path"])

            writer.writerow([
                datetime.now().isoformat(),
                filename,
                class_name,
                round(confidence, 4),
                heatmap_path
            ])
    except Exception as e:
        print(f"[❌ Error saving prediction log] {e}")
