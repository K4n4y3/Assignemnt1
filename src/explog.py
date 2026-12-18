"""Experiment log: every training run appends one row to experiments.csv."""
import csv
import json
import os
import uuid
from datetime import datetime

LOG_PATH = os.environ.get("EXPLOG", os.path.join(os.path.dirname(__file__), "..", "experiments.csv"))
FIELDS = ["date", "run_id", "task", "name", "split", "hparams", "epochs",
          "val_acc", "test_acc", "train_time_s", "notes"]


def log_run(task, name, hparams, val_acc, train_time_s, epochs=None, test_acc=None,
            split="track", notes=""):
    row = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "run_id": uuid.uuid4().hex[:8],
        "task": task,
        "name": name,
        "split": split,
        "hparams": json.dumps(hparams, sort_keys=True, default=str),
        "epochs": epochs,
        "val_acc": None if val_acc is None else round(float(val_acc), 5),
        "test_acc": None if test_acc is None else round(float(test_acc), 5),
        "train_time_s": round(float(train_time_s), 1),
        "notes": notes,
    }
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def read_log():
    import pandas as pd
    if not os.path.exists(LOG_PATH):
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(LOG_PATH)
