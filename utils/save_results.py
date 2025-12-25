# utils/save_results.py
import csv
import os

TABLE_PATH = "results/tables/link_prediction_results.csv"

def append_results(method, epoch=None, auc=None, ap=None, notes=""):
    os.makedirs(os.path.dirname(TABLE_PATH), exist_ok=True)
    file_exists = os.path.isfile(TABLE_PATH)
    
    with open(TABLE_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            # Write header if file is new
            writer.writerow(["Method", "BestEpoch", "AUC", "AP", "Notes"])
        writer.writerow([method, epoch, auc, ap, notes])
