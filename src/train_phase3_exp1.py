
"""Train Phase 3 Experiment 1 using WeightedRandomSampler without touching the test split."""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    recall_score,
)
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from .dataset import CLASS_NAMES
from .manifest_dataset import build_manifest_datasets
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict, list[int], list[int]]:
    model.eval()

    total_loss = 0.0
    true_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)

            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "macro_f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
    }

    recalls = recall_score(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    for class_name, recall in zip(CLASS_NAMES, recalls):
        metrics[f"recall_{class_name}"] = float(recall)

    return metrics, true_labels, predicted_labels


def save_confusion_matrix(
    true_labels: list[int],
    predicted_labels: list[int],
    output_directory: Path,
) -> None:
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2],
    )

    np.savetxt(
        output_directory / "validation_confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
        header="benign,malignant,normal",
        comments="",
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    figure, axis = plt.subplots(figsize=(6, 5))
    display.plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title(
        "Validation confusion matrix - Experiment 1"
    )

    figure.tight_layout()
    figure.savefig(
        output_directory / "validation_confusion_matrix.png",
        dpi=160,
    )

    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--run-name",
        default="experiment1_sampler_seed42",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    set_seed(config["project"]["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    artifact_directory = Path(
        config["logging"]["artifact_dir"]
    )
    run_directory = (
        Path(config["logging"]["log_dir"]) / args.run_name
    )

    artifact_directory.mkdir(parents=True, exist_ok=True)
    run_directory.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(run_directory))

    datasets = build_manifest_datasets(
        manifest_path=config["data"]["manifest_path"],
        data_root=config["data"]["root"],
        image_size=config["data"]["image_size"],
    )

    train_targets = torch.tensor(
        datasets["train"].targets,
        dtype=torch.long,
    )

    class_counts = torch.bincount(
        train_targets,
        minlength=len(CLASS_NAMES),
    ).float()

    if torch.any(class_counts == 0):
        raise ValueError(
            f"At least one class has no training images: "
            f"{class_counts.tolist()}"
        )

    class_sampling_weights = 1.0 / class_counts
    sample_weights = class_sampling_weights[train_targets]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=config["training"]["batch_size"],
            sampler=sampler,
            num_workers=config["data"]["num_workers"],
            pin_memory=device.type == "cuda",
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=config["data"]["num_workers"],
            pin_memory=device.type == "cuda",
        ),
    }

    model = build_model(
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    checkpoint_path = (
        artifact_directory /
        config["logging"]["checkpoint_name"]
    )

    metrics_path = (
        artifact_directory /
        f"{args.run_name}_metrics.jsonl"
    )

    hparams = {
        "model": config["model"]["name"],
        "image_size": config["data"]["image_size"],
        "batch_size": config["training"]["batch_size"],
        "learning_rate": config["training"]["learning_rate"],
        "weight_decay": config["training"]["weight_decay"],
        "seed": config["project"]["seed"],
        "sampling_strategy": "WeightedRandomSampler",
        "replacement": True,
        "loss_function": "CrossEntropyLoss",
    }

    writer.add_text(
        "hyperparameters",
        json.dumps(hparams, indent=2),
    )

    best_validation_f1 = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"Device: {device}")
    print(f"Class counts: {class_counts.tolist()}")
    print(
        "Class sampling weights: "
        f"{class_sampling_weights.tolist()}"
    )
    print("Loss function: unweighted CrossEntropyLoss")
    print("Sampling strategy: WeightedRandomSampler")
    print("Test split is intentionally not loaded.")

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for epoch in range(
            1,
            config["training"]["epochs"] + 1,
        ):
            model.train()
            training_loss = 0.0

            for images, labels in loaders["train"]:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                logits = model(images)
                loss = criterion(logits, labels)

                loss.backward()
                optimizer.step()

                training_loss += loss.item() * labels.size(0)

            training_loss /= len(loaders["train"].dataset)

            validation_metrics, _, _ = evaluate(
                model=model,
                loader=loaders["validation"],
                criterion=criterion,
                device=device,
            )

            record = {
                "epoch": epoch,
                "train_loss": training_loss,
                "validation_loss": validation_metrics["loss"],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "validation_recall_benign": (
                    validation_metrics["recall_benign"]
                ),
                "validation_recall_malignant": (
                    validation_metrics["recall_malignant"]
                ),
                "validation_recall_normal": (
                    validation_metrics["recall_normal"]
                ),
            }

            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()

            writer.add_scalar(
                "loss/train",
                training_loss,
                epoch,
            )
            writer.add_scalar(
                "loss/validation",
                validation_metrics["loss"],
                epoch,
            )
            writer.add_scalar(
                "metrics/validation_macro_f1",
                validation_metrics["macro_f1"],
                epoch,
            )

            for class_name in CLASS_NAMES:
                writer.add_scalar(
                    f"metrics/recall_{class_name}",
                    validation_metrics[f"recall_{class_name}"],
                    epoch,
                )

            print(
                f"Epoch {epoch:02d} | "
                f"train loss: {training_loss:.4f} | "
                f"val macro F1: "
                f"{validation_metrics['macro_f1']:.4f}"
            )

            if validation_metrics["macro_f1"] > best_validation_f1:
                best_validation_f1 = validation_metrics["macro_f1"]
                best_epoch = epoch
                epochs_without_improvement = 0

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "validation_macro_f1": best_validation_f1,
                        "config": config,
                    },
                    checkpoint_path,
                )
            else:
                epochs_without_improvement += 1

            if (
                epochs_without_improvement
                >= config["training"]["early_stopping_patience"]
            ):
                print(
                    "Early stopping: validation macro F1 "
                    "did not improve."
                )
                break

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    best_metrics, true_labels, predicted_labels = evaluate(
        model=model,
        loader=loaders["validation"],
        criterion=criterion,
        device=device,
    )

    save_confusion_matrix(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        output_directory=artifact_directory,
    )

    summary = {
        "run_name": args.run_name,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_f1,
        "validation_metrics_at_best_checkpoint": best_metrics,
        "class_counts": class_counts.tolist(),
        "class_sampling_weights": (
            class_sampling_weights.tolist()
        ),
        "sampling_strategy": "WeightedRandomSampler",
        "loss_function": "unweighted CrossEntropyLoss",
        "test_split_used": False,
    }

    (
        artifact_directory / f"{args.run_name}_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    writer.add_hparams(
        hparams,
        {
            "best_validation_macro_f1": best_validation_f1,
        },
    )

    writer.close()

    print(f"\nBest epoch: {best_epoch}")
    print(
        "Best validation macro F1: "
        f"{best_validation_f1:.4f}"
    )
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")
    print("Validation confusion matrix saved.")
    print("Test split was not used.")


if __name__ == "__main__":
    main()
