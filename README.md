# Architectural Style Classifier

Image classifiers for 45 architectural styles, trained on 8,839 openly licensed photos and measured
three ways: on photos of buildings never seen in training, on where the errors go, and on 79
buildings that sources describe as mixing two or three styles.

**Site:** <https://bakjunheepark.github.io/architectural-classifier/>, served from this repository's
`gh-pages` branch. It reads a photo in the browser with a compact model, not one of the models below,
and presents the project in three pages: Process, Outcomes and Conclusions.

## Results

| Model | Test top-1 (95% interval) | Top-3 | Recall over styles | Mixed-style: every style / at least one |
|---|---|---|---|---|
| DINOv2 ViT-L/14, fine-tuned | 86.6% (83.2 to 89.9) | 95.9% | 80.0% | 21.5% / 82.3% |
| the same, second seed | 87.1% (83.7 to 90.1) | 96.2% | 80.1% | 19.0% / 84.8% |
| EfficientNetV2-L, gradual unfreezing | 74.2% (69.3 to 78.4) | 88.2% | 67.2% | 13.9% / 73.4% |
| ResNet-50, two stages | 69.9% (65.0 to 74.3) | 86.0% | 63.1% | 6.3% / 62.0% |

The test split is 1,755 photos of 939 buildings. Intervals come from resampling buildings. Each run
kept the epoch with the best validation accuracy and was scored once on the test split
(`results/test_ledger.csv`). The findings below are for the first DINOv2 run.

- **Models.** DINOv2 is 12.4 points ahead of EfficientNetV2-L (9.7 to 15.5) on the same photos.
  Its two seeds differ by 0.5 points (-1.8 to +0.8).
- **Two groups of styles.** Top-1 is 88.5% on the 20 styles from outside the European and American
  canon and 84.8% on the 25 canon styles, a difference of +3.7 points (-2.9 to +10.6). The two
  groups come from different photo collections, so this does not separate style from collection.
  The same recipe trained on the 25 canon styles alone scores 85.1% on their 894 test photos.
- **Weak styles.** Six styles have recall under 50%, among them Khmer (0%) and Achaemenid (13%),
  whose training photos come mostly from one site.
- **Where the errors go.** Counting each building once, 13.1% of errors land on a style that a
  published link relates to the true one (5.0 times chance), 29.2% on a style of the same world
  region (3.5 times) and 30.9% on a style that one of the mixed-style buildings combines with it
  (4.5 times).
- **Mixed styles.** The top guesses include at least one of a building's styles for 82.3% of the
  79 buildings (73.4 to 89.9) and all of them for 21.5% (13.9 to 31.6).

Every table, figure and page in `results/` is written by `asu report` from saved predictions:
[`results/README.md`](results/README.md) compares the models and
[`results/runs/dinov2_vitl_finetune/README.md`](results/runs/dinov2_vitl_finetune/README.md) has
the full page of one run. The trained weights are not in this repository.

## Data

The images are not in this repository. `metadata/` holds their record:

| File | What it holds |
|---|---|
| `manifest.parquet` | one row per photo: path, style, split, building, label evidence, title, creator, source page, licence |
| `styles.csv` | the 45 styles, their group (`canon25` or `added20`) and world region |
| `relationships.csv` | 14 links between canon styles published by Xu et al. (2014) |
| `hybrids.csv` | the 79 mixed-style test buildings: Wikidata id, styles, source pages |
| `hybrid_photos.csv` | their 158 photos, with credit and licence |

- **Sources.** 4,480 photos of the 20 added styles collected from Wikimedia Commons by Seolin Jung,
  4,103 photos of the 25 canon styles from the Xu et al. (2014) benchmark, and 256 Commons photos
  added for eight styles.
- **Licence.** A photo is used only if its licence is on record: CC BY-SA (5,821), CC BY (1,339),
  public domain (1,290) or CC0 (389). Commons credits 213 of them to an unknown or anonymous author.
- **Split.** 6,215 train, 869 validation and 1,755 test photos, split by building within a style.
  34 sites that are filed under more than one style have photos on more than one side of the split
  (72 test photos). The mixed-style buildings are not in the training data.
- **Labels.** A named source states the style for 2,654 photos and Wikidata confirms it for 1,274
  more; the other 4,911 have only the folder they were filed in. The labels and their sources were
  compiled with AI assistance and were not checked by a second person.

## Method

Three recipes (`src/asu/train/recipes.py`), each starting from pretrained weights:

- ResNet-50 at 299 pixels: the head first, then every layer at a lower rate.
- EfficientNetV2-L at 299 pixels: layers unfrozen in groups from the head back, with lower rates
  for earlier layers.
- DINOv2 ViT-L/14 with registers at 448 pixels: layer-wise rates, label smoothing, sampling
  balanced by building, and predictions averaged over a photo and its mirror image.

Accuracy intervals resample buildings. Two models are compared on the same photos, with an exact
sign test over buildings. Chance for the related errors comes from attaching each reference's links
to styles at random within their group. For a mixed-style building the probabilities are averaged
over its two photos and as many top guesses as it has styles are compared with those styles.

## Reproduce

```bash
uv sync --extra vision --extra report
uv run pytest                        # the tests, including checks of the tracked records and results
uv run asu report --split test       # rebuilds results/ from the saved predictions; needs no images
```

Training needs the images in `../data/` (or `ASU_DATA_DIR`), at the paths the manifest lists:

```bash
uv run asu train --recipe dinov2_vitl_finetune
uv run asu evaluate --run outputs/runs/dinov2_vitl_finetune                # validation and the mixed-style buildings
uv run asu evaluate --run outputs/runs/dinov2_vitl_finetune --split test   # once per run
uv run asu report --runs outputs/runs --split test
```

The reported runs were trained on one L40S GPU with Modal (`cloud/modal_app.py`).

## Credits

- Seolin Jung, *International Architectural Styles - Combined* (Kaggle).
- Zhe Xu, Dacheng Tao, Ya Zhang, Junjie Wu, Ah Chung Tsoi. *Architectural Style Classification Using
  Multinomial Latent Logistic Regression.* ECCV 2014.
- Wikimedia Commons contributors, for every photo; Wikidata, for building records and style statements.
- Kaiming He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. Mingxing Tan and
  Quoc Le, *EfficientNetV2*, ICML 2021. Maxime Oquab et al., *DINOv2*, TMLR 2024. Timothée Darcet
  et al., *Vision Transformers Need Registers*, ICLR 2024. Pretrained weights from torchvision and
  from timm (Ross Wightman, *PyTorch Image Models*).

This project was built with an AI coding assistant (Claude, by Anthropic), which was used to write
the code, compile the data records and draft this text.

## Licence

The code is under the MIT licence ([`LICENSE`](LICENSE)). The photos are not part of this repository
and each keeps its own licence, recorded with its creator in `metadata/`.
