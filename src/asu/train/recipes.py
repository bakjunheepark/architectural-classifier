"""Named training recipes: which network, how it is unfrozen, and at what learning rates.

A recipe is a list of phases. Each phase trains the classifier head plus a number of layer groups
counted back from the head, for some epochs, at a head learning rate; groups further from the head
train at a fraction of it (`lr_decay` per group). Every phase starts a fresh optimiser and a
one-cycle learning-rate schedule. Groups that are not trained in a phase are left exactly as they
are: their batch-norm statistics and stochastic depth are switched off as well.

Three recipes are compared, one per family (MAIN): `resnet` (the baseline), `efficientnet` (gradual
unfreezing) and `dinov2` (a self-supervised vision transformer, fine-tuned). `smoke` is a tiny
network for the tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

FAMILIES = ("resnet", "efficientnet", "dinov2")


@dataclass(frozen=True)
class Phase:
    name: str
    epochs: int
    groups: int  # layer groups being trained, counted from the head: 1 is the head alone
    lr: float  # learning rate of the head


@dataclass(frozen=True)
class Recipe:
    name: str
    about: str
    model: str
    image_size: int
    batch_size: int
    phases: tuple[Phase, ...]
    family: str = ""
    lr_decay: float = 0.5  # each group further from the head trains at this fraction of the one before
    weight_decay: float = 0.1
    label_smoothing: float = 0.0
    augment: str = "basic"  # "basic" or "strong" (see asu.train.data.make_transforms)
    resize: str = "squash"  # "squash" to a square, or "crop" keeping the building's proportions
    balance: str = (
        "none"  # "building": a landmark with a hundred photos is not drawn a hundred times as often
    )
    flip_at_test: bool = False  # average the prediction over the image and its mirror image

    @property
    def epochs(self) -> int:
        return sum(phase.epochs for phase in self.phases)

    def to_dict(self) -> dict:
        return asdict(self)


def _gradual(
    lr_head: float, lr_first: float, lr_last: float, groups: int, epochs_per_phase: int
) -> tuple[Phase, ...]:
    """Head alone, then one more group per phase with the rate rising from lr_first to lr_last, then all layers."""
    phases = [Phase("head", epochs_per_phase, 1, lr_head)]
    for n in range(1, groups):
        lr = lr_first + (n - 1) / (groups - 1) * (lr_last - lr_first)
        phases.append(Phase(f"top {n + 1} groups", epochs_per_phase, n + 1, lr))
    phases.append(Phase("all layers", epochs_per_phase, groups, lr_last))
    return tuple(phases)


RESNET50 = Recipe(
    name="resnet50_two_stage",
    about="Baseline: ResNet-50 (ImageNet), head first, then every layer at one lower rate.",
    family="resnet",
    model="resnet50",
    image_size=299,
    batch_size=64,
    phases=(Phase("head", 4, 1, 1e-3), Phase("all layers", 8, 5, 1e-4)),
    lr_decay=1.0,
)

EFFICIENTNET_L = Recipe(
    name="efficientnetv2_l_gradual",
    about="EfficientNetV2-L (ImageNet) with gradual unfreezing and lower rates for earlier layers.",
    family="efficientnet",
    model="efficientnet_v2_l",
    image_size=299,
    batch_size=64,
    phases=_gradual(lr_head=2e-3, lr_first=5e-5, lr_last=5e-4, groups=5, epochs_per_phase=2),
)

DINOV2_L = Recipe(
    name="dinov2_vitl_finetune",
    about=(
        "DINOv2 ViT-L/14 fine-tuned with layer-wise rates, uncropped proportions, label smoothing, "
        "building-balanced sampling and grey-scale augmentation."
    ),
    family="dinov2",
    model="dinov2_vitl14",
    image_size=448,
    batch_size=32,
    phases=(Phase("head", 2, 1, 1e-3), Phase("all layers", 10, 7, 1e-4)),
    lr_decay=0.55,
    weight_decay=0.05,
    label_smoothing=0.1,
    augment="strong",
    resize="crop",
    balance="building",
    flip_at_test=True,
)

SMOKE = Recipe(
    name="smoke",
    about="A tiny untrained network for tests: checks that the pipeline runs, nothing more.",
    family="test",
    model="resnet18",
    image_size=64,
    batch_size=8,
    phases=(Phase("head", 1, 1, 1e-3), Phase("all layers", 1, 5, 1e-4)),
)


MAIN = (RESNET50.name, EFFICIENTNET_L.name, DINOV2_L.name)
RECIPES = {recipe.name: recipe for recipe in (RESNET50, EFFICIENTNET_L, DINOV2_L, SMOKE)}


def shortened(recipe: Recipe, batch_size: int = 8, image_size: int | None = None) -> Recipe:
    """The same recipe with one epoch per phase and a small batch: for checking that it runs, on any machine.

    image_size, if given, also shrinks the pictures: a laptop cannot hold the gradients of a large
    network at 448 pixels.
    """
    phases = tuple(replace(phase, epochs=1) for phase in recipe.phases)
    size = min(recipe.image_size, image_size or recipe.image_size)
    return replace(recipe, phases=phases, batch_size=min(recipe.batch_size, batch_size), image_size=size)


def get_recipe(name: str) -> Recipe:
    if name not in RECIPES:
        raise KeyError(f"Unknown recipe {name!r}. Known: {sorted(RECIPES)}")
    return RECIPES[name]


def run_name(
    recipe: str, cohort: str | None = None, seed: int | None = None, limit: int | None = None
) -> str:
    """Folder name of a run: the recipe, then whatever sets it apart from the plain run of that recipe.

    `limit` is a cap on the images per style: such a run must not land in the folder of the full one.
    """
    parts = [
        recipe,
        cohort or "",
        f"seed{seed}" if seed is not None else "",
        f"limit{limit}" if limit else "",
    ]
    return ".".join(part for part in parts if part)
