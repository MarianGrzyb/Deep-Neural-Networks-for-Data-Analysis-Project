# Final evaluation of the selected Phase 3 model on the held-out test set.

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import CLASS_NAMES
from src.manifest_dataset import build_manifest_datasets
from src.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/phase3_experiment1.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "artifacts/phase3/experiment1_sampler/"
            "best_experiment1_sampler.pth"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/phase3/final_evaluation",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if checkpoint["config"]["model"]["name"] != config["model"]["name"]:
        raise ValueError("Model architecture does not match the checkpoint.")

    if checkpoint["config"]["model"]["num_classes"] != config["model"]["num_classes"]:
        raise ValueError("Number of classes does not match the checkpoint.")

    datasets = build_manifest_datasets(
        manifest_path=config["data"]["manifest_path"],
        data_root=config["data"]["root"],
        image_size=config["data"]["image_size"],
    )

    test_dataset = datasets["test"]

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = build_model(
        num_classes=config["model"]["num_classes"],
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()

    true_labels = []
    predicted_labels = []
    predicted_probabilities = []
    total_loss = 0.0

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Validation macro F1: {checkpoint['validation_macro_f1']:.6f}")
    print(f"Test samples: {len(test_dataset)}")
    print("Evaluating the test split only.")

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)

            total_loss += loss.item() * labels.size(0)

            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(
                logits.argmax(dim=1).cpu().tolist()
            )
            predicted_probabilities.extend(
                probabilities.cpu().tolist()
            )

    labels = list(range(len(CLASS_NAMES)))

    test_loss = total_loss / len(test_dataset)
    accuracy = accuracy_score(true_labels, predicted_labels)
    macro_precision = precision_score(
        true_labels, predicted_labels,
        labels=labels, average="macro", zero_division=0
    )
    macro_recall = recall_score(
        true_labels, predicted_labels,
        labels=labels, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        true_labels, predicted_labels,
        labels=labels, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        true_labels, predicted_labels,
        labels=labels, average="weighted", zero_division=0
    )

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=labels,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=labels,
    )

    metrics = {
        "test_split_used": True,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_macro_f1": float(checkpoint["validation_macro_f1"]),
        "test_samples": len(test_dataset),
        "test_loss": float(test_loss),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class_metrics": report,
        "confusion_matrix": matrix.tolist(),
    }

    with (output_dir / "test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"actual_{name}" for name in CLASS_NAMES],
        columns=[f"predicted_{name}" for name in CLASS_NAMES],
    )
    matrix_df.to_csv(output_dir / "test_confusion_matrix.csv")

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Experiment 1 — Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        output_dir / "test_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.show()
    plt.close()

    predictions_df = pd.DataFrame({
        "relative_path": test_dataset.records["relative_path"].tolist(),
        "true_label": [CLASS_NAMES[index] for index in true_labels],
        "predicted_label": [
            CLASS_NAMES[index] for index in predicted_labels
        ],
    })

    for index, class_name in enumerate(CLASS_NAMES):
        predictions_df[f"probability_{class_name}"] = [
            probabilities[index]
            for probabilities in predicted_probabilities
        ]

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    print("\\nFinal test results")
    print("------------------")
    print(f"Test loss:       {test_loss:.4f}")
    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall:    {macro_recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")
    print(f"Weighted F1:     {weighted_f1:.4f}")

    print("\\nPer-class results")
    print("-----------------")
    for class_name in CLASS_NAMES:
        class_metrics = report[class_name]
        print(
            f"{class_name}: "
            f"precision={class_metrics['precision']:.4f}, "
            f"recall={class_metrics['recall']:.4f}, "
            f"f1={class_metrics['f1-score']:.4f}, "
            f"support={int(class_metrics['support'])}"
        )

    print("\\nConfusion matrix")
    print("----------------")
    print(matrix)

    print(f"\\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
