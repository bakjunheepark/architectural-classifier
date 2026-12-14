# resnet50_two_stage

Baseline: ResNet-50 (ImageNet), head first, then every layer at one lower rate. Trained on 6215 photos of 45 styles. Measured on the test split: 1755 photos of 939 buildings. Data version `8bcd626d841c`.

Intervals are 95%, from resampling buildings. Exact values are in `tables/`.

| Measure | test split |
|---|---|
| Top-1 accuracy | 69.9% (65.0 to 74.3) |
| Top-3 accuracy | 86.0% (82.5 to 89.0) |
| Recall averaged over styles | 63.1% (60.5 to 65.9) |
| F1 averaged over styles | 62.3% |
| Accuracy counted once per building | 71.7% |
| Calibration error | 8.2% |

![Training curves](figures/training_curves.png)

## Question 1: are the added styles learned as well as the canon styles?

- Top-1 accuracy is 69.0% on the 20 added styles and 70.8% on the 25 canon styles: a difference of -1.8 pts (-11.4 to +7.0).
- Recall averaged over styles differs by -0.5 pts (added minus canon). Between two styles with the same number of training photos and the same share taken by their largest site, the fitted difference is -7.1 pts (-25.4 to +14.8).
- Styles with recall under 50%: Jain (0%), Khmer (5%, one site is 100% of its training photos), Bauhaus (8%), Moorish (9%, one site is 57% of its training photos), Palladian (10%), Edwardian (18%), Georgian (33%), Swahili (37%), Pueblo (38%, one site is 100% of its training photos), American Foursquare (47%).
- Every added style comes from one photo collection and every canon style from another, so this comparison cannot separate the styles from the way their photos were collected.

![Recall per style](figures/recall_by_style.png)

![Recall against training photos](figures/recall_against_training.png)

## Question 2: when it is wrong, does it choose a related style?

Counted on test split. Every building counts once, shared equally among its photos, so that one much-photographed site cannot decide where a style's errors go: a building with four photos, one of them named wrongly, adds a quarter of an error. That gives 266.0 errors among 939 buildings (528 of 1755 photos are named wrongly; `tables/confusion.csv` has the plain count of photos).

| Reference | Related pairs | Share of errors on them | By chance | Times chance | p |
|---|---|---|---|---|---|
| Published links (canon styles only) | 14 | 8.1% | 2.2% | 3.7 | 0.001 |
| Same world region | 56 | 20.4% | 7.5% | 2.7 | < 0.001 |
| Mixed in one building | 59 | 17.6% | 6.6% | 2.7 | < 0.001 |

The share is of all errors: those that land on a style the reference relates to the true one. Chance is the same share with the reference's links attached to the styles at random, every style staying in its cohort: 79.7% of the errors stay inside the cohort of the true style, and a comparison across all styles would count that as relatedness. `p` is the share of such relabellings that reach the observed share.

![Errors on related styles](figures/related_errors.png)

![The most confused pairs](figures/largest_confusions.png)

![Where the errors go](figures/confusion.png)

![Styles as the model groups them](figures/style_tree.png)

## Question 3: can it see mixed styles?

For each of 79 buildings that sources describe as mixing two or three styles, the probabilities are averaged over its two photos and its top guesses (as many as it has styles) are compared with those styles.

| Measure | All buildings |
|---|---|
| Every style found | 6.3% (1.3 to 12.7) |
| At least one style found | 62.0% (50.6 to 72.2) |
| Share of styles found | 34.0% (27.8 to 40.5) |
| Probability on the true styles | 18.7% (15.2 to 22.4) |
| Rank score of the styles | 50.0% (43.8 to 56.6) |
| Overlap of guesses and styles | 24.7% (19.7 to 30.6) |

![Mixed-style recovery](figures/hybrid_summary.png)

![Building by building](figures/hybrid_ranks.png)

Buildings labelled Colonial are shown apart, because the Colonial class in training may not match what those buildings show:

| Buildings | Number | Every style found | At least one found | Share of styles found |
|---|---|---|---|---|
| with a Colonial label | 14 | 0.0% | 42.9% | 21.4% |
| without a Colonial label | 65 | 7.7% | 66.1% | 36.7% |

## Parts of the data, and confidence

| Part | Photos | Top-1 |
|---|---|---|
| All photos | 1755 | 69.9% (65.0 to 74.3) |
| Cohort: added20 | 861 | 69.0% (61.2 to 76.0) |
| Cohort: canon25 | 894 | 70.8% (65.5 to 76.0) |
| Label evidence: sourced | 499 | 70.7% (55.8 to 83.1) |
| Label evidence: wikidata | 257 | 70.8% (63.2 to 79.3) |
| Label evidence: folder only | 999 | 69.3% (65.6 to 72.7) |
| Colour photos | 1663 | 70.0% (65.0 to 74.7) |
| Black-and-white photos | 92 | 67.4% (56.2 to 77.7) |

![Accuracy on parts of the data](figures/slices.png)

![Confidence against accuracy](figures/calibration.png)
