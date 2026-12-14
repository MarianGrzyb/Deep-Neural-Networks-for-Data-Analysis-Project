# Phase 3 clean data manifest

## Source

- Source collection: `Datasets`
- Seed: `42`

## Cleaning protocol

1. Ignore annotation masks.
2. Remove every hash with conflicting class labels.
3. Deduplicate same-label hashes.
4. Create a new 70/15/15 stratified split.

## Audit result

- Raw image files: 1965
- Unique hashes before cleaning: 1630
- Removed conflicting hash groups: 335
- Final clean unique images: 1295

## Final split

| split      |   benign |   malignant |   normal |   total |
|:-----------|---------:|------------:|---------:|--------:|
| train      |       39 |         846 |       20 |     905 |
| validation |        8 |         182 |        5 |     195 |
| test       |        8 |         182 |        5 |     195 |

The test split must remain untouched until final evaluation.
