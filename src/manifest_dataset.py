"""Dataset loader for the clean Phase 3 manifest."""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from .dataset import CLASS_NAMES, build_transforms


class ManifestImageDataset(Dataset):
    """Load images listed in a Phase 3 CSV manifest."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        data_root: str | Path,
        split: str,
        transform,
    ) -> None:
        self.data_root = Path(data_root)
        self.transform = transform

        self.records = (
            manifest[manifest["split"] == split]
            .sort_values("relative_path")
            .reset_index(drop=True)
        )

        if self.records.empty:
            raise ValueError(f"No records found for split: {split}")

        self.targets = self.records["label_index"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records.iloc[index]
        image_path = self.data_root / record["relative_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        image_tensor = self.transform(image)
        label = int(record["label_index"])

        return image_tensor, label


def build_manifest_datasets(
    manifest_path: str | Path,
    data_root: str | Path,
    image_size: int,
) -> dict[str, ManifestImageDataset]:
    """Create train, validation, and test datasets from a CSV manifest."""

    manifest = pd.read_csv(manifest_path)

    expected_labels = {
        class_name: index
        for index, class_name in enumerate(CLASS_NAMES)
    }

    actual_labels = (
        manifest[["label", "label_index"]]
        .drop_duplicates()
        .set_index("label")["label_index"]
        .to_dict()
    )

    if actual_labels != expected_labels:
        raise ValueError(
            f"Unexpected label mapping: {actual_labels}"
        )

    train_transform, evaluation_transform = build_transforms(image_size)

    return {
        "train": ManifestImageDataset(
            manifest,
            data_root,
            split="train",
            transform=train_transform,
        ),
        "validation": ManifestImageDataset(
            manifest,
            data_root,
            split="validation",
            transform=evaluation_transform,
        ),
        "test": ManifestImageDataset(
            manifest,
            data_root,
            split="test",
            transform=evaluation_transform,
        ),
    }
