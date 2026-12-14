# Results

Built by `asu report` on 2026-12-13 from saved predictions, on the **test** split (1755 photos of 939 buildings), data version `8bcd626d841c`. Nothing here is typed by hand: rerun the command to rebuild every table, figure and page.

The test split has been scored 6 times so far (`test_ledger.csv`).

## Models

| Model | Top-1 | Top-3 | Recall over styles | Per building | Canon 25 | Added 20 | Mixed: every style | Mixed: at least one |
|---|---|---|---|---|---|---|---|---|
| [dinov2_vitl_finetune.seed14](runs/dinov2_vitl_finetune.seed14/README.md) | 87.1% (83.7 to 90.1) | 96.2% | 80.1% | 87.5% | 85.6% | 88.6% | 19.0% | 84.8% |
| [dinov2_vitl_finetune](runs/dinov2_vitl_finetune/README.md) | 86.6% (83.2 to 89.9) | 95.9% | 80.0% | 87.8% | 84.8% | 88.5% | 21.5% | 82.3% |
| [efficientnetv2_l_gradual](runs/efficientnetv2_l_gradual/README.md) | 74.2% (69.3 to 78.4) | 88.2% | 67.2% | 74.5% | 74.8% | 73.5% | 13.9% | 73.4% |
| [resnet50_two_stage](runs/resnet50_two_stage/README.md) | 69.9% (65.0 to 74.3) | 86.0% | 63.1% | 71.7% | 70.8% | 69.0% | 6.3% | 62.0% |

![Models compared](figures/models.png)

`dinov2_vitl_finetune` against each other model on the same photos: the difference in top-1 with its interval, and the exact sign test.

| A | B | Photos | A minus B | Buildings where A is better | Buildings where B is better | Sign test over buildings |
|---|---|---|---|---|---|---|
| dinov2_vitl_finetune | dinov2_vitl_finetune.seed14 | 1755 | -0.5 pts (-1.8 to +0.8) | 24 | 24 | p = 1.000 |
| dinov2_vitl_finetune | efficientnetv2_l_gradual | 1755 | +12.4 pts (+9.7 to +15.5) | 180 | 31 | p < 0.001 |
| dinov2_vitl_finetune | resnet50_two_stage | 1755 | +16.7 pts (+13.4 to +20.2) | 207 | 24 | p < 0.001 |

## Trained on one cohort only

A model that only has to tell one cohort's styles apart, measured on that cohort's photos.

| Model | Top-1 | Top-3 | Recall over styles | Per building | Mixed: every style | Mixed: at least one | Cohort |
|---|---|---|---|---|---|---|---|
| [dinov2_vitl_finetune.canon25](runs/dinov2_vitl_finetune.canon25/README.md) | 85.1% (80.3 to 89.5) | 96.8% | 79.5% | 86.0% | 20.7% | 100.0% | canon25 |

Against the model of the same recipe trained on all 45 styles, on the same photos (a negative difference means the 45-style model is better on them):

| A | B | Photos | A minus B | Buildings where A is better | Buildings where B is better | Sign test over buildings |
|---|---|---|---|---|---|---|
| dinov2_vitl_finetune.canon25 | dinov2_vitl_finetune | 894 | +0.3 pts (-1.8 to +2.3) | 25 | 22 | p = 0.771 |
