import json
import os
from datetime import datetime

HISTORY_FILE = "history.json"


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        return []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=4)


def add_experiment(experiment):
    history = load_history()

    new_experiment = {
        "id": len(history) + 1,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": experiment.get("model", "Unknown"),
        "samples_per_class": experiment.get("samples_per_class", 0),
        "total_samples": experiment.get("total_samples", 0),
        "test_samples": experiment.get("test_samples", 0),
        "accuracy": experiment.get("accuracy", 0),
        "macro_f1": experiment.get("macro_f1", 0),
        "precision": experiment.get("precision", 0),
        "recall": experiment.get("recall", 0),
        "training_time": experiment.get("training_time", "N/A"),
        "device": experiment.get("device", "CPU"),
        "device_choice": experiment.get("device_choice", "auto"),
        "epochs": experiment.get("epochs", 0),
        "batch_size": experiment.get("batch_size", 0)
    }

    history.append(new_experiment)
    save_history(history)

    return new_experiment


def create_report():
    history = load_history()

    report = []
    report.append("Arabic Long-Document Classification Project")
    report.append("Experiment History Report")
    report.append("=" * 60)
    report.append("")

    if not history:
        report.append("No experiments found.")
        return "\n".join(report)

    for exp in history:
        report.append(f"Experiment ID: {exp.get('id')}")
        report.append(f"Date: {exp.get('timestamp')}")
        report.append(f"Model: {exp.get('model')}")
        report.append(f"Samples per Class: {exp.get('samples_per_class')}")
        report.append(f"Total Samples: {exp.get('total_samples')}")
        report.append(f"Test Samples: {exp.get('test_samples')}")
        report.append(f"Epochs: {exp.get('epochs')}")
        report.append(f"Batch Size: {exp.get('batch_size')}")
        report.append(f"Accuracy: {exp.get('accuracy')}%")
        report.append(f"Macro F1: {exp.get('macro_f1')}%")
        report.append(f"Precision: {exp.get('precision')}%")
        report.append(f"Recall: {exp.get('recall')}%")
        report.append(f"Training Time: {exp.get('training_time')}")
        report.append(f"Requested Device: {exp.get('device_choice')}")
        report.append(f"Used Device: {exp.get('device')}")
        report.append("-" * 60)

    return "\n".join(report)