# dinov2_vitl_finetune.seed14

DINOv2 ViT-L/14 fine-tuned with layer-wise rates, uncropped proportions, label smoothing, building-balanced sampling and grey-scale augmentation. Trained on 6215 photos of 45 styles. Measured on the test split: 1755 photos of 939 buildings. Data version `8bcd626d841c`.

Intervals are 95%, from resampling buildings. Exact values are in `tables/`.

| Measure | test split |
|---|---|
| Top-1 accuracy | 87.1% (83.7 to 90.1) |
| Top-3 accuracy | 96.2% (94.5 to 97.6) |
| Recall averaged over styles | 80.1% (77.6 to 82.9) |
| F1 averaged over styles | 80.3% |
| Accuracy counted once per building | 87.5% |
| Calibration error | 10.4% |

![Training curves](figures/training_curves.png)

## Question 1: are the added styles learned as well as the canon styles?

- Top-1 accuracy is 88.6% on the 20 added styles and 85.6% on the 25 canon styles: a difference of +3.0 pts (-3.3 to +9.8).
- Recall averaged over styles differs by +3.2 pts (added minus canon). Between two styles with the same number of training photos and the same share taken by their largest site, the fitted difference is +6.3 pts (-7.3 to +25.6).
- Styles with recall under 50%: Khmer (0%, one site is 100% of its training photos), Achaemenid (7%, one site is 74% of its training photos), Pueblo (23%, one site is 100% of its training photos), American Foursquare (33%), Bauhaus (38%), Edwardian (41%).
- Every added style comes from one photo collection and every canon style from another, so this comparison cannot separate the styles from the way their photos were collected.

![Recall per style](figures/recall_by_style.png)

![Recall against training photos](figures/recall_against_training.png)

## Question 2: when it is wrong, does it choose a related style?

Counted on test split. Every building counts once, shared equally among its photos, so that one much-photographed site cannot decide where a style's errors go: a building with four photos, one of them named wrongly, adds a quarter of an error. That gives 117.5 errors among 939 buildings (227 of 1755 photos are named wrongly; `tables/confusion.csv` has the plain count of photos).

| Reference | Related pairs | Share of errors on them | By chance | Times chance | p |
|---|---|---|---|---|---|
| Published links (canon styles only) | 14 | 12.6% | 2.5% | 5.1 | 0.001 |
| Same world region | 56 | 29.5% | 8.1% | 3.6 | 0.001 |
| Mixed in one building | 59 | 29.6% | 6.8% | 4.3 | < 0.001 |

The share is of all errors: those that land on a style the reference relates to the true one. Chance is the same share with the reference's links attached to the styles at random, every style staying in its cohort: 85.9% of the errors stay inside the cohort of the true style, and a comparison across all styles would count that as relatedness. `p` is the share of such relabellings that reach the observed share.

![Errors on related styles](figures/related_errors.png)

![The most confused pairs](figures/largest_confusions.png)

![Where the errors go](figures/confusion.png)

![Styles as the model groups them](figures/style_tree.png)

## Question 3: can it see mixed styles?

For each of 79 buildings that sources describe as mixing two or three styles, the probabilities are averaged over its two photos and its top guesses (as many as it has styles) are compared with those styles.

| Measure | All buildings |
|---|---|
| Every style found | 19.0% (11.4 to 27.9) |
| At least one style found | 84.8% (75.9 to 92.4) |
| Share of styles found | 51.7% (45.4 to 57.8) |
| Probability on the true styles | 21.6% (18.4 to 24.8) |
| Rank score of the styles | 66.3% (60.6 to 71.6) |
| Overlap of guesses and styles | 40.8% (34.2 to 47.5) |

![Mixed-style recovery](figures/hybrid_summary.png)

![Building by building](figures/hybrid_ranks.png)

Buildings labelled Colonial are shown apart, because the Colonial class in training may not match what those buildings show:

| Buildings | Number | Every style found | At least one found | Share of styles found |
|---|---|---|---|---|
| with a Colonial label | 14 | 0.0% | 85.7% | 42.9% |
| without a Colonial label | 65 | 23.1% | 84.6% | 53.6% |

## Parts of the data, and confidence

| Part | Photos | Top-1 |
|---|---|---|
| All photos | 1755 | 87.1% (83.7 to 90.1) |
| Cohort: added20 | 861 | 88.6% (83.6 to 93.2) |
| Cohort: canon25 | 894 | 85.6% (80.6 to 89.9) |
| Label evidence: sourced | 499 | 82.8% (72.3 to 92.0) |
| Label evidence: wikidata | 257 | 93.8% (89.8 to 96.8) |
| Label evidence: folder only | 999 | 87.5% (84.6 to 90.1) |
| Colour photos | 1663 | 87.0% (83.4 to 90.3) |
| Black-and-white photos | 92 | 88.0% (80.0 to 94.7) |

![Accuracy on parts of the data](figures/slices.png)

![Confidence against accuracy](figures/calibration.png)
