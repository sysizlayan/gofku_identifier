import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHITECTURES = {
    "mobilenet_v2": models.mobilenet_v2,
    "mobilenet_v3_large": models.mobilenet_v3_large,
    "mobilenet_v3_small": models.mobilenet_v3_small,
    "resnet18": models.resnet18,
    "resnet34": models.resnet34,
    "resnet50": models.resnet50,
    "efficientnet_b0": models.efficientnet_b0,
}


class CatClassifier(nn.Module):
    """Wrapper around torchvision backbone with custom classification head and export mode."""

    def __init__(
        self,
        arch: str = "mobilenet_v3_large",
        num_classes: int = 2,
        pretrained: bool = True,
        export_mode: bool = False,
    ):
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes
        self.export_mode = export_mode

        if arch not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{arch}'. Choose from: {list(SUPPORTED_ARCHITECTURES.keys())}"
            )

        model_fn = SUPPORTED_ARCHITECTURES[arch]
        if pretrained:
            weights = "DEFAULT"
        else:
            weights = None

        base_model = model_fn(weights=weights)

        # Replace classification head
        if arch.startswith("mobilenet_v3"):
            in_features = base_model.classifier[3].in_features
            base_model.classifier[3] = nn.Linear(in_features, num_classes)
        elif arch == "mobilenet_v2" or arch.startswith("efficientnet"):
            in_features = base_model.classifier[1].in_features
            base_model.classifier[1] = nn.Linear(in_features, num_classes)
        elif arch.startswith("resnet"):
            in_features = base_model.fc.in_features
            base_model.fc = nn.Linear(in_features, num_classes)
        elif arch.startswith("efficientnet"):
            in_features = base_model.classifier[1].in_features
            base_model.classifier[1] = nn.Linear(in_features, num_classes)

        self.backbone = base_model
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if self.export_mode:
            return self.softmax(logits)
        return logits


def get_model(
    arch: str = "mobilenet_v3_large",
    num_classes: int = 2,
    pretrained: bool = True,
    export_mode: bool = False,
) -> CatClassifier:
    """Instantiate a CatClassifier model."""
    return CatClassifier(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        export_mode=export_mode,
    )

