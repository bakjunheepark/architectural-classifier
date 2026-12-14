"""The networks, each with its layers divided into groups for gradual unfreezing.

A group list starts with the classifier head and ends with the earliest layers. Each group is a
list of parameter-name prefixes.
"""

from __future__ import annotations

import torch
from torch import nn

_RESNET_GROUPS = [["fc"], ["layer4"], ["layer3"], ["layer2"], ["conv1", "bn1", "layer1"]]
_DINOV2 = {
    "dinov2_vits14": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_reg4_dinov2.lvd142m",
}
MODELS = ("resnet18", "resnet50", "efficientnet_v2_s", "efficientnet_v2_m", "efficientnet_v2_l", *_DINOV2)


def efficientnet_groups(stages: int) -> list[list[str]]:
    """The classifier, then the feature stages two at a time from the last one back; the rest form the earliest group."""
    groups = [["classifier"]]
    for last in (stages - 1, stages - 3, stages - 5):
        groups.append([f"features.{last - 1}", f"features.{last}"])
    groups.append([f"features.{n}" for n in range(stages - 6)])
    return groups


def vit_groups(depth: int, parts: int = 6) -> list[list[str]]:
    """The head, then the transformer blocks in `parts` equal runs from the last one back.

    The earliest run also holds the patch embedding and the position, class and register tokens.
    """
    run = depth // parts
    groups = [["head", "fc_norm", "norm"]]
    for first in range(depth - run, -1, -run):
        blocks = [f"blocks.{block}" for block in range(first, first + run)]
        groups.append(blocks + (["patch_embed", "pos_embed", "cls_token", "reg_token"] if first == 0 else []))
    return groups


def _torchvision_weights(name: str):
    """The pretrained weights used for a torchvision network."""
    from torchvision import models

    if name == "resnet50":
        return models.ResNet50_Weights.IMAGENET1K_V2
    if name == "resnet18":
        return models.ResNet18_Weights.IMAGENET1K_V1
    return getattr(models, f"EfficientNet_V2_{name[-1].upper()}_Weights").IMAGENET1K_V1


def input_statistics(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(mean, standard deviation) per colour channel that the network's pretrained weights expect their pictures scaled with.

    Read from the weights' own description, because it differs: EfficientNetV2-L was trained on
    pictures scaled with 0.5 and 0.5, the other networks here with the ImageNet statistics.
    """
    if name in _DINOV2:
        import timm

        expected = timm.get_pretrained_cfg(_DINOV2[name])
    elif name in MODELS:
        expected = _torchvision_weights(name).transforms()
    else:
        raise KeyError(f"Unknown model {name!r}. Known: {list(MODELS)}")
    return tuple(expected.mean), tuple(expected.std)


def build_model(
    name: str, num_classes: int, pretrained: bool = True, image_size: int | None = None
) -> tuple[nn.Module, list[list[str]]]:
    """The network with a fresh classifier for num_classes, and its layer groups (head first)."""
    if name in _DINOV2:
        import timm

        model = timm.create_model(
            _DINOV2[name], pretrained=pretrained, num_classes=num_classes, img_size=image_size or 518
        )
        return model, vit_groups(len(model.blocks))
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}. Known: {list(MODELS)}")
    from torchvision import models

    model = getattr(models, name)(weights=_torchvision_weights(name) if pretrained else None)
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, _RESNET_GROUPS
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model, efficientnet_groups(len(model.features))


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _in_group(parameter_name: str, prefixes: list[str]) -> bool:
    return any(parameter_name == prefix or parameter_name.startswith(prefix + ".") for prefix in prefixes)


def group_of(parameter_name: str, groups: list[list[str]]) -> int:
    """Index of the group a parameter belongs to. Raises if no group claims it."""
    for index, prefixes in enumerate(groups):
        if _in_group(parameter_name, prefixes):
            return index
    raise KeyError(f"Parameter {parameter_name!r} is in no layer group")


def set_trainable(model: nn.Module, groups: list[list[str]], count: int) -> list[nn.Module]:
    """Train the first `count` groups (the head and the layers nearest it); freeze the rest. Returns the frozen modules.

    A frozen module must also be kept in evaluation mode while the others train (see run_epoch):
    otherwise its batch-norm statistics drift towards the new pictures and its stochastic depth
    drops blocks, and "frozen" layers give other features than the pretrained ones.
    """
    for name, parameter in model.named_parameters():
        parameter.requires_grad = group_of(name, groups) < count
    frozen = {prefix for prefixes in groups[count:] for prefix in prefixes}
    return [module for name, module in model.named_modules() if name in frozen]


def optimizer_groups(model: nn.Module, groups: list[list[str]], lr: float, lr_decay: float) -> list[dict]:
    """One optimiser group per trainable layer group: the head at lr, each group further back at lr_decay times less."""
    by_group: dict[int, list[torch.nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            by_group.setdefault(group_of(name, groups), []).append(parameter)
    return [
        {"params": parameters, "lr": lr * lr_decay**index} for index, parameters in sorted(by_group.items())
    ]
