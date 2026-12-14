"""Build a clean leakage-free Phase 3 manifest from Datasets."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


CLASS_NAMES = ("benign", "malignant", "normal")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def calculate_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def collect_source_images(
    data_root: Path,
    source_collection: str,
) -> pd.DataFrame:
    source_root = data_root / source_collection
    rows = []

    for label in CLASS_NAMES:
        class_directory = source_root / label

        if not class_directory.is_dir():
            raise FileNotFoundError(
                f"Missing expected directory: {class_directory}"
            )

        for image_path in sorted(class_directory.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            if "_Annotation" in image_path.name:
                continue

            rows.append(
                {
                    "relative_path": image_path.relative_to(data_root).as_posix(),
                    "label": label,
                    "sha256": calculate_sha256(image_path),
                }
            )

    return pd.DataFrame(rows)


def create_split(clean_images: pd.DataFrame, seed: int) -> pd.DataFrame:
    train_validation_index, test_index = next(
        StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=seed,
        ).split(clean_images, clean_images["label"])
    )

    train_validation = clean_images.iloc[train_validation_index].copy()
    test = clean_images.iloc[test_index].copy()

    train_index, validation_index = next(
        StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.15 / 0.85,
            random_state=seed,
        ).split(train_validation, train_validation["label"])
    )

    train = train_validation.iloc[train_index].copy()
    validation = train_validation.iloc[validation_index].copy()

    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"

    manifest = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )

    manifest["label_index"] = manifest["label"].map(
        {label: index for index, label in enumerate(CLASS_NAMES)}
    )

    return manifest[
        ["relative_path", "split", "label", "label_index", "sha256"]
    ].sort_values(
        ["split", "label", "relative_path"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--source-collection",
        default="Datasets",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    output_directory = Path(args.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    raw_images = collect_source_images(
        data_root,
        args.source_collection,
    )

    selected_rows = []
    group_rows = []

    for image_hash, group in raw_images.groupby("sha256", sort=True):
        labels = sorted(group["label"].unique())

        if len(labels) > 1:
            status = "removed_label_conflict"
        elif len(group) > 1:
            status = "deduplicated_same_label"
            selected_rows.append(
                group.sort_values("relative_path").iloc[0].to_dict()
            )
        else:
            status = "unique"
            selected_rows.append(group.iloc[0].to_dict())

        group_rows.append(
            {
                "sha256": image_hash,
                "file_count": len(group),
                "labels": ", ".join(labels),
                "status": status,
            }
        )

    hash_groups = pd.DataFrame(group_rows)
    clean_images = pd.DataFrame(selected_rows)

    available_labels = set(clean_images["label"])
    missing_labels = set(CLASS_NAMES) - available_labels

    if missing_labels:
        raise ValueError(
            f"Cannot create a three-class split. Missing: {missing_labels}"
        )

    manifest = create_split(clean_images, args.seed)

    split_counts = (
        manifest.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["train", "validation", "test"])
        .reindex(columns=CLASS_NAMES, fill_value=0)
    )

    split_counts["total"] = split_counts.sum(axis=1)

    raw_images.to_csv(
        output_directory / "manifest_raw_datasets.csv",
        index=False,
    )

    hash_groups.to_csv(
        output_directory / "hash_groups.csv",
        index=False,
    )

    manifest.to_csv(
        output_directory / "manifest_phase3_clean.csv",
        index=False,
    )

    conflict_count = int(
        (hash_groups["status"] == "removed_label_conflict").sum()
    )

    summary = "\n".join(
        [
            "# Phase 3 clean data manifest",
            "",
            "## Source",
            "",
            f"- Source collection: `{args.source_collection}`",
            f"- Seed: `{args.seed}`",
            "",
            "## Cleaning protocol",
            "",
            "1. Ignore annotation masks.",
            "2. Remove every hash with conflicting class labels.",
            "3. Deduplicate same-label hashes.",
            "4. Create a new 70/15/15 stratified split.",
            "",
            "## Audit result",
            "",
            f"- Raw image files: {len(raw_images)}",
            f"- Unique hashes before cleaning: {raw_images['sha256'].nunique()}",
            f"- Removed conflicting hash groups: {conflict_count}",
            f"- Final clean unique images: {len(manifest)}",
            "",
            "## Final split",
            "",
            split_counts.to_markdown(),
            "",
            "The test split must remain untouched until final evaluation.",
        ]
    )

    (output_directory / "phase3_data_summary.md").write_text(
        summary + "\n",
        encoding="utf-8",
    )

    metadata = {
        "seed": args.seed,
        "source_collection": args.source_collection,
        "raw_images": len(raw_images),
        "clean_unique_images": len(manifest),
        "conflicting_hash_groups_removed": conflict_count,
    }

    (output_directory / "phase3_data_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(summary)


if __name__ == "__main__":
    main()
