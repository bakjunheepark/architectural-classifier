# efficientnetv2_l_gradual

EfficientNetV2-L (ImageNet) with gradual unfreezing and lower rates for earlier layers. Trained on 6215 photos of 45 styles. Measured on the test split: 1755 photos of 939 buildings. Data version `8bcd626d841c`.

Intervals are 95%, from resampling buildings. Exact values are in `tables/`.

| Measure | test split |
|---|---|
| Top-1 accuracy | 74.2% (69.3 to 78.4) |
| Top-3 accuracy | 88.2% (84.1 to 91.5) |
| Recall averaged over styles | 67.2% (64.6 to 70.3) |
| F1 averaged over styles | 67.4% |
| Accuracy counted once per building | 74.5% |
| Calibration error | 8.7% |

![Training curves](figures/training_curves.png)

## Question 1: are the added styles learned as well as the canon styles?

- Top-1 accuracy is 73.5% on the 20 added styles and 74.8% on the 25 canon styles: a difference of -1.3 pts (-10.9 to +7.1).
- Recall averaged over styles differs by +0.2 pts (added minus canon). Between two styles with the same number of training photos and the same share taken by their largest site, the fitted difference is -6.3 pts (-21.5 to +11.6).
- Styles with recall under 50%: Jain (5%), Edwardian (12%), Moorish (16%, one site is 57% of its training photos), Khmer (19%, one site is 100% of its training photos), Georgian (25%), Bauhaus (31%), Palladian (35%), Pueblo (38%, one site is 100% of its training photos), Achaemenid (40%, one site is 74% of its training photos).
- Every added style comes from one photo collection and every canon style from another, so this comparison cannot separate the styles from the way their photos were collected.

![Recall per style](figures/recall_by_style.png)

![Recall against training photos](figures/recall_against_training.png)

## Question 2: when it is wrong, does it choose a related style?

Counted on test split. Every building counts once, shared equally among its photos, so that one much-photographed site cannot decide where a style's errors go: a building with four photos, one of them named wrongly, adds a quarter of an error. That gives 239.1 errors among 939 buildings (453 of 1755 photos are named wrongly; `tables/confusion.csv` has the plain count of photos).

| Reference | Related pairs | Share of errors on them | By chance | Times chance | p |
|---|---|---|---|---|---|
| Published links (canon styles only) | 14 | 6.5% | 2.2% | 2.9 | 0.014 |
| Same world region | 56 | 21.3% | 7.6% | 2.8 | < 0.001 |
| Mixed in one building | 59 | 19.7% | 6.6% | 3.0 | < 0.001 |

The share is of all errors: those that land on a style the reference relates to the true one. Chance is the same share with the reference's links attached to the styles at random, every style staying in its cohort: 79.1% of the errors stay inside the cohort of the true style, and a comparison across all styles would count that as relatedness. `p` is the share of such relabellings that reach the observed share.

![Errors on related styles](figures/related_errors.png)

![The most confused pairs](figures/largest_confusions.png)

![Where the errors go](figures/confusion.png)

![Styles as the model groups them](figures/style_tree.png)

## Question 3: can it see mixed styles?

For each of 79 buildings that sources describe as mixing two or three styles, the probabilities are averaged over its two photos and its top guesses (as many as it has styles) are compared with those styles.

| Measure | All buildings |
|---|---|
| Every style found | 13.9% (6.3 to 22.8) |
| At least one style found | 73.4% (63.3 to 83.5) |
| Share of styles found | 43.7% (36.7 to 50.6) |
| Probability on the true styles | 22.8% (19.1 to 26.6) |
| Rank score of the styles | 58.7% (52.1 to 65.1) |
| Overlap of guesses and styles | 33.8% (27.4 to 40.5) |

![Mixed-style recovery](figures/hybrid_summary.png)

![Building by building](figures/hybrid_ranks.png)

Buildings labelled Colonial are shown apart, because the Colonial class in training may not match what those buildings show:

| Buildings | Number | Every style found | At least one found | Share of styles found |
|---|---|---|---|---|
| with a Colonial label | 14 | 0.0% | 64.3% | 32.1% |
| without a Colonial label | 65 | 16.9% | 75.4% | 46.2% |

## Parts of the data, and confidence

| Part | Photos | Top-1 |
|---|---|---|
| All photos | 1755 | 74.2% (69.3 to 78.4) |
| Cohort: added20 | 861 | 73.5% (65.5 to 80.7) |
| Cohort: canon25 | 894 | 74.8% (70.0 to 79.8) |
| Label evidence: sourced | 499 | 72.1% (56.7 to 84.9) |
| Label evidence: wikidata | 257 | 79.4% (72.2 to 87.1) |
| Label evidence: folder only | 999 | 73.9% (70.6 to 77.0) |
| Colour photos | 1663 | 74.3% (69.2 to 78.7) |
| Black-and-white photos | 92 | 72.8% (61.8 to 82.6) |

![Accuracy on parts of the data](figures/slices.png)

![Confidence against accuracy](figures/calibration.png)
