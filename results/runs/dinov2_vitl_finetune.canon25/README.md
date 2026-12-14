# dinov2_vitl_finetune.canon25

DINOv2 ViT-L/14 fine-tuned with layer-wise rates, uncropped proportions, label smoothing, building-balanced sampling and grey-scale augmentation. Trained on 3031 photos of 25 styles. Measured on the test split: 894 photos of 514 buildings. Data version `8bcd626d841c`.

Intervals are 95%, from resampling buildings. Exact values are in `tables/`.

| Measure | test split |
|---|---|
| Top-1 accuracy | 85.1% (80.3 to 89.5) |
| Top-3 accuracy | 96.8% (94.8 to 98.4) |
| Recall averaged over styles | 79.5% (76.0 to 83.1) |
| F1 averaged over styles | 79.9% |
| Accuracy counted once per building | 86.0% |
| Calibration error | 10.4% |

![Training curves](figures/training_curves.png)

## Question 1: are the added styles learned as well as the canon styles?

- This run has one cohort only: canon25 85.1%.
- Styles with recall under 50%: Achaemenid (13%, one site is 74% of its training photos), American Foursquare (27%), Edwardian (47%).
- Every added style comes from one photo collection and every canon style from another, so this comparison cannot separate the styles from the way their photos were collected.

![Recall per style](figures/recall_by_style.png)

![Recall against training photos](figures/recall_against_training.png)

## Question 2: when it is wrong, does it choose a related style?

Counted on test split. Every building counts once, shared equally among its photos, so that one much-photographed site cannot decide where a style's errors go: a building with four photos, one of them named wrongly, adds a quarter of an error. That gives 71.9 errors among 514 buildings (133 of 894 photos are named wrongly; `tables/confusion.csv` has the plain count of photos).

| Reference | Related pairs | Share of errors on them | By chance | Times chance | p |
|---|---|---|---|---|---|
| Published links (canon styles only) | 14 | 24.4% | 4.7% | 5.2 | < 0.001 |
| Same world region | 35 | 23.9% | 11.7% | 2.0 | 0.031 |
| Mixed in one building | 23 | 20.6% | 7.7% | 2.7 | 0.014 |

The share is of all errors: those that land on a style the reference relates to the true one. Chance is the same share with the reference's links attached to the styles at random. `p` is the share of such relabellings that reach the observed share.

![Errors on related styles](figures/related_errors.png)

![The most confused pairs](figures/largest_confusions.png)

![Where the errors go](figures/confusion.png)

![Styles as the model groups them](figures/style_tree.png)

## Question 3: can it see mixed styles?

For each of 29 buildings that sources describe as mixing two or three styles, the probabilities are averaged over its two photos and its top guesses (as many as it has styles) are compared with those styles.

| Measure | All buildings |
|---|---|
| Every style found | 20.7% (6.9 to 37.9) |
| At least one style found | 100.0% (100.0 to 100.0) |
| Share of styles found | 59.8% (52.9 to 67.2) |
| Probability on the true styles | 23.2% (18.7 to 27.8) |
| Rank score of the styles | 72.4% (64.9 to 79.4) |
| Overlap of guesses and styles | 46.7% (37.5 to 57.2) |

![Mixed-style recovery](figures/hybrid_summary.png)

![Building by building](figures/hybrid_ranks.png)

Buildings labelled Colonial are shown apart, because the Colonial class in training may not match what those buildings show:

| Buildings | Number | Every style found | At least one found | Share of styles found |
|---|---|---|---|---|
| with a Colonial label | 3 | 0.0% | 100.0% | 50.0% |
| without a Colonial label | 26 | 23.1% | 100.0% | 60.9% |

## Parts of the data, and confidence

| Part | Photos | Top-1 |
|---|---|---|
| All photos | 894 | 85.1% (80.3 to 89.5) |
| Cohort: canon25 | 894 | 85.1% (80.3 to 89.5) |
| Label evidence: sourced | 255 | 86.7% (72.2 to 95.8) |
| Label evidence: wikidata | 168 | 89.3% (78.8 to 96.6) |
| Label evidence: folder only | 471 | 82.8% (78.3 to 87.1) |
| Colour photos | 864 | 85.0% (80.2 to 89.3) |
| Black-and-white photos | 30 | 90.0% (79.3 to 100.0) |

![Accuracy on parts of the data](figures/slices.png)

![Confidence against accuracy](figures/calibration.png)
