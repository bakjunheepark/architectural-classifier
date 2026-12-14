# dinov2_vitl_finetune

DINOv2 ViT-L/14 fine-tuned with layer-wise rates, uncropped proportions, label smoothing, building-balanced sampling and grey-scale augmentation. Trained on 6215 photos of 45 styles. Measured on the test split: 1755 photos of 939 buildings. Data version `8bcd626d841c`.

Intervals are 95%, from resampling buildings. Exact values are in `tables/`.

| Measure | test split |
|---|---|
| Top-1 accuracy | 86.6% (83.2 to 89.9) |
| Top-3 accuracy | 95.9% (94.3 to 97.3) |
| Recall averaged over styles | 80.0% (77.6 to 83.0) |
| F1 averaged over styles | 80.5% |
| Accuracy counted once per building | 87.8% |
| Calibration error | 10.5% |

![Training curves](figures/training_curves.png)

## Question 1: are the added styles learned as well as the canon styles?

- Top-1 accuracy is 88.5% on the 20 added styles and 84.8% on the 25 canon styles: a difference of +3.7 pts (-2.9 to +10.6).
- Recall averaged over styles differs by +3.2 pts (added minus canon). Between two styles with the same number of training photos and the same share taken by their largest site, the fitted difference is +5.7 pts (-8.9 to +24.9).
- Styles with recall under 50%: Khmer (0%, one site is 100% of its training photos), Achaemenid (13%, one site is 74% of its training photos), Edwardian (35%), American Foursquare (40%), Jain (43%), Pueblo (46%, one site is 100% of its training photos).
- Every added style comes from one photo collection and every canon style from another, so this comparison cannot separate the styles from the way their photos were collected.

![Recall per style](figures/recall_by_style.png)

![Recall against training photos](figures/recall_against_training.png)

## Question 2: when it is wrong, does it choose a related style?

Counted on test split. Every building counts once, shared equally among its photos, so that one much-photographed site cannot decide where a style's errors go: a building with four photos, one of them named wrongly, adds a quarter of an error. That gives 114.6 errors among 939 buildings (235 of 1755 photos are named wrongly; `tables/confusion.csv` has the plain count of photos).

| Reference | Related pairs | Share of errors on them | By chance | Times chance | p |
|---|---|---|---|---|---|
| Published links (canon styles only) | 14 | 13.1% | 2.6% | 5.0 | 0.002 |
| Same world region | 56 | 29.2% | 8.4% | 3.5 | 0.002 |
| Mixed in one building | 59 | 30.9% | 6.8% | 4.5 | < 0.001 |

The share is of all errors: those that land on a style the reference relates to the true one. Chance is the same share with the reference's links attached to the styles at random, every style staying in its cohort: 87.3% of the errors stay inside the cohort of the true style, and a comparison across all styles would count that as relatedness. `p` is the share of such relabellings that reach the observed share.

![Errors on related styles](figures/related_errors.png)

![The most confused pairs](figures/largest_confusions.png)

![Where the errors go](figures/confusion.png)

![Styles as the model groups them](figures/style_tree.png)

## Question 3: can it see mixed styles?

For each of 79 buildings that sources describe as mixing two or three styles, the probabilities are averaged over its two photos and its top guesses (as many as it has styles) are compared with those styles.

| Measure | All buildings |
|---|---|
| Every style found | 21.5% (13.9 to 31.6) |
| At least one style found | 82.3% (73.4 to 89.9) |
| Share of styles found | 51.7% (44.7 to 58.2) |
| Probability on the true styles | 21.9% (18.8 to 24.9) |
| Rank score of the styles | 66.8% (60.9 to 72.3) |
| Overlap of guesses and styles | 41.6% (34.8 to 48.5) |

![Mixed-style recovery](figures/hybrid_summary.png)

![Building by building](figures/hybrid_ranks.png)

Buildings labelled Colonial are shown apart, because the Colonial class in training may not match what those buildings show:

| Buildings | Number | Every style found | At least one found | Share of styles found |
|---|---|---|---|---|
| with a Colonial label | 14 | 7.1% | 78.6% | 42.9% |
| without a Colonial label | 65 | 24.6% | 83.1% | 53.6% |

## Parts of the data, and confidence

| Part | Photos | Top-1 |
|---|---|---|
| All photos | 1755 | 86.6% (83.2 to 89.9) |
| Cohort: added20 | 861 | 88.5% (83.2 to 93.2) |
| Cohort: canon25 | 894 | 84.8% (80.0 to 89.2) |
| Label evidence: sourced | 499 | 82.4% (71.9 to 91.8) |
| Label evidence: wikidata | 257 | 90.7% (83.3 to 95.9) |
| Label evidence: folder only | 999 | 87.7% (84.8 to 90.3) |
| Colour photos | 1663 | 86.7% (83.0 to 89.9) |
| Black-and-white photos | 92 | 85.9% (77.5 to 92.9) |

![Accuracy on parts of the data](figures/slices.png)

![Confidence against accuracy](figures/calibration.png)
