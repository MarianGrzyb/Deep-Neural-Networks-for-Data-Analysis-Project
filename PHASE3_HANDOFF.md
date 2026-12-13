# Phase 3 handoff

## Clean-data protocol

The supplied train/validation/test folders contained duplicate images and
conflicting Benign/Normal labels.

For Phase 3, the raw `Datasets` collection was audited with SHA-256 hashes.

Cleaning protocol:

1. Ignore annotation masks.
2. Remove every image hash occurring with conflicting labels.
3. Keep one representative for same-label duplicates.
4. Create a new stratified 70/15/15 split with seed 42.
5. Do not use the final test split until the final selected model is evaluated.

## Final clean dataset

| Split | Benign | Malignant | Normal | Total |
|---|---:|---:|---:|---:|
| Train | 39 | 846 | 20 | 905 |
| Validation | 8 | 182 | 5 | 195 |
| Test | 8 | 182 | 5 | 195 |

The dataset remains strongly imbalanced. In particular, validation and test
contain only five Normal images each, so minority-class metrics are unstable.

## Baseline

Configuration:

- Model: pretrained ResNet-18
- Input size: 224 x 224
- Loss: weighted cross-entropy
- Optimizer: AdamW
- Seed: 42
- Validation metric: macro F1
- Test split used during baseline selection: no

Run command:

```bash
python -m src.train_phase3 \
  --config configs/phase3_baseline.yaml \
  --run-name baseline_seed42
