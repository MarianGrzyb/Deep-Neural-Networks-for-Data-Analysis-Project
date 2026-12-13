"""Audit duplicate images and create a leakage-free Phase 3 split."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


CLASS_NAMES = ("benign", "malignant", "normal")
SOURCE_SPLITS = ("train", "validation", "test")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def calculate_sha256(file_path: Path) -> str:
    """Return a content hash for one image file."""
    hasher = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def collect_images(data_root: Path) -> pd.DataFrame:
    """Read image paths, source labels, splits, and content hashes."""
    records = []

    for source_split in SOURCE_SPLITS:
        for label in CLASS_NAMES:
            class_directory = data_root / source_split / label

            if not class_directory.is_dir():
                raise FileNotFoundError(
                    f"Missing expected directory: {class_directory}"
                )

            for image_path in sorted(class_directory.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                if "_Annotation" in image_path.name:
                    continue

                records.append(
                    {
                        "relative_path": image_path.relative_to(data_root).as_posix(),
                        "source_split": source_split,
                        "label": label,
                        "sha256": calculate_sha256(image_path),
                    }
                )

    return pd.DataFrame(records)


def create_clean_split(
    unique_images: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    """Create a new 70/15/15 stratified split from unique images."""
    train_validation_index, test_index = next(
        StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=seed,
        ).split(unique_images, unique_images["label"])
    )

    train_validation = unique_images.iloc[train_validation_index].copy()
    test = unique_images.iloc[test_index].copy()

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

    clean_manifest = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )

    return clean_manifest.sort_values(
        ["split", "label", "relative_path"]
    ).reset_index(drop=True)


def make_summary(
    raw_images: pd.DataFrame,
    duplicate_groups: pd.DataFrame,
    clean_manifest: pd.DataFrame,
    output_directory: Path,
    seed: int,
) -> str:
    """Create a readable Markdown audit report."""
    conflicting_groups = duplicate_groups[
        duplicate_groups["status"] == "removed_label_conflict"
    ]

    duplicate_groups_same_label = duplicate_groups[
        duplicate_groups["status"] == "deduplicated_same_label"
    ]

    split_counts = (
        clean_manifest.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["train", "validation", "test"])
        .reindex(columns=CLASS_NAMES, fill_value=0)
    )

    table = split_counts.copy()
    table["total"] = table.sum(axis=1)

    lines = [
        "# Phase 3 dataset audit",
        "",
        "## Purpose",
        "",
        "Create a leakage-free, stratified split for Phase 3 experiments.",
        "",
        "## Raw supplied data",
        "",
        f"- Raw image files: {len(raw_images)}",
        f"- Unique image hashes: {raw_images['sha256'].nunique()}",
        f"- Hash groups with conflicting labels: {len(conflicting_groups)}",
        (
            "- Hash groups duplicated with the same label: "
            f"{len(duplicate_groups_same_label)}"
        ),
        "",
        "## Cleaning protocol",
        "",
        "1. Remove every hash that occurs with more than one class label.",
        "2. Keep one representative for same-label duplicate hashes.",
        "3. Create a new 70/15/15 stratified split using seed "
        f"`{seed}`.",
        "4. Keep the final test split untouched until final evaluation.",
        "",
        "## Clean manifest counts",
        "",
        table.to_markdown(),
        "",
        f"- Final unique, usable images: {len(clean_manifest)}",
        "- Duplicate hashes cannot occur across final splits.",
        "",
        "## Output files",
        "",
        f"- `{output_directory / 'manifest_clean.csv'}`",
        f"- `{output_directory / 'duplicate_groups.csv'}`",
        f"- `{output_directory / 'audit_summary.md'}`",
    ]

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    output_directory = Path(args.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    raw_images = collect_images(data_root)

    duplicate_rows = []
    selected_rows = []

    for image_hash, group in raw_images.groupby("sha256", sort=True):
        labels = sorted(group["label"].unique())
        source_splits = sorted(group["source_split"].unique())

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

        duplicate_rows.append(
            {
                "sha256": image_hash,
                "file_count": len(group),
                "labels": ", ".join(labels),
                "source_splits": ", ".join(source_splits),
                "status": status,
            }
        )

    duplicate_groups = pd.DataFrame(duplicate_rows)
    unique_images = pd.DataFrame(selected_rows)

    clean_manifest = create_clean_split(
        unique_images=unique_images,
        seed=args.seed,
    )

    clean_manifest.insert(
        3,
        "label_index",
        clean_manifest["label"].map(
            {label: index for index, label in enumerate(CLASS_NAMES)}
        ),
    )

    raw_images.to_csv(
        output_directory / "manifest_raw.csv",
        index=False,
    )

    duplicate_groups.to_csv(
        output_directory / "duplicate_groups.csv",
        index=False,
    )

    clean_manifest.to_csv(
        output_directory / "manifest_clean.csv",
        index=False,
    )

    summary = make_summary(
        raw_images=raw_images,
        duplicate_groups=duplicate_groups,
        clean_manifest=clean_manifest,
        output_directory=output_directory,
        seed=args.seed,
    )

    (output_directory / "audit_summary.md").write_text(
        summary,
        encoding="utf-8",
    )

    metadata = {
        "seed": args.seed,
        "raw_image_files": len(raw_images),
        "unique_hashes": int(raw_images["sha256"].nunique()),
        "final_usable_images": len(clean_manifest),
    }

    (output_directory / "audit_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(summary)


if __name__ == "__main__":
    main()
