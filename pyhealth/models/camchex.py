from typing import Any

import torch
import torch.nn as nn
import torchvision

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel

FRONTAL = 1
LATERAL = 2

SUPPORTED_BACKBONES = {
    "convnext_tiny": 768,
    "convnext_small": 768,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pad_study_images(
    images: list[tuple[torch.Tensor, ...]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pads every study to the same number of images so they fit in one tensor.

    Args:
        images: List with one entry per study. Entry[0] are the study's
            images, shape (n_images, C, H, W).

    Returns:
        padded: All studies stacked, shape (batch, max_images, C, H, W), with
            zero images filling the empty slots.
        mask: Shape (batch, max_images). True for real images, False if it's padding.
    """

    max_images = 0
    if len(images) == 0:
        raise ValueError("images is empty, batch needs at least one study")
    for study in images:
        n = study[0].shape[0]
        if n == 0:
            raise ValueError("A study has no images")
        if n > max_images:
            max_images = n

    first = images[0][0]
    batch_size = len(images)
    channels = first.shape[1]
    height = first.shape[2]
    width = first.shape[3]
    padded = torch.zeros(
        (batch_size, max_images, channels, height, width), dtype=first.dtype
    )
    mask = torch.zeros((batch_size, max_images), dtype=torch.bool)

    for i in range(batch_size):
        study_images = images[i][0]
        n = study_images.shape[0]
        padded[i, :n] = study_images
        mask[i, :n] = True
    return (padded, mask)


class ViewEncoder(nn.Module):
    """ConvNeXt image network that turns each image into a feature map.

    Both models use the same class, so they see images in the same way. It
    expects pixels between 0 and 1, which is what the time_image processor
    gives by default. Grey images are copied to 3 channels, then normalized
    with ImageNet's mean and std, because the pretrained weights expect that.

    Args:
        backbone: "convnext_tiny" or "convnext_small" from torchvision
        pretrained: If True, loads the ImageNet-1k weights (downloads once).
    """

    def __init__(
        self, backbone: str = "convnext_tiny", pretrained: bool = False
    ) -> None:
        super().__init__()

        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"backbone must be one of {list(SUPPORTED_BACKBONES)}, got {backbone}."
            )

        if pretrained:
            weights = "DEFAULT"
        else:
            weights = None

        network = torchvision.models.get_model(backbone, weights=weights)
        self.features = network.features
        self.out_channels = SUPPORTED_BACKBONES[backbone]
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Turns a batch of images into feature maps

        Args:
            x: Images, shape (n, C, H, W), pixels between 0 and 1. 1-channel
            images are copied to 3 channels.

        Returns:
            Feature maps, shape (n, out_channels, H / 32, W / 32).
        """

        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = x - self.mean
        x = x / self.std
        x = self.features(x)
        return x


class CaMCheXSingleView(BaseModel):
    """Single-view baseline: scores each image alone, then averages per study

    Each image goes through a ConvNeXt encoder, average pooling and a linear
    layer to get its own scores. A study's probabilities are the average of
    its images' probabilities, the same as the authors' code

    Args:
        dataset: Sample dataset with an image input that uses the time_image
            processor (one entry per study) and one multilabel output for
            the labels.
        image_key: Name of the image input. Defaults to "images"
        backbone: Which ConvNeXt to use. Defaults to "convnext_tiny"
        pretrained: If True, loads ImageNet weights. Defaults to False
        dropout: Dropout before the last layer, defaults to 0.0.

    Examples:
        >>> model = CaMCheXSingleView(dataset, backbone= "convnext_tiny")
        >>> out = model(**batch)
        >>> sorted(out)
        ['logit', 'loss', 'y_prob', 'y_true']
    """

    def __init__(
        self,
        dataset: SampleDataset,
        image_key: str = "images",
        backbone: str = "convnext_tiny",
        pretrained: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(dataset=dataset)
        if image_key not in self.feature_keys:
            raise ValueError(f"image_key {image_key} is not an input of the dataset")

        self.image_key = image_key
        self.label_key = self.label_keys[0]
        self.encoder = ViewEncoder(backbone=backbone, pretrained=pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(
            self.encoder.out_channels, self.label_processor.output_size()
        )

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Scores each image, then averages the probabilities per study.

        Returns:
            logit and y_prob, shape (batch, n_labels). Also loss and y_true
            when the labels are passed in.
        """

        padded, mask = pad_study_images(kwargs[self.image_key])
        padded = padded.to(self.device)
        mask = mask.to(self.device)
        batch_size = padded.shape[0]
        n_slots = padded.shape[1]

        flat_mask = mask.flatten()

        x = padded.flatten(0, 1)
        x = x[flat_mask]
        x = self.encoder(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        image_logits = self.head(x)

        n_labels = image_logits.shape[1]
        all_logits = torch.zeros((batch_size * n_slots, n_labels), device=self.device)
        all_logits[flat_mask] = image_logits
        all_logits = all_logits.reshape(batch_size, n_slots, n_labels)

        weights = mask.unsqueeze(-1).float()
        y_prob = torch.sigmoid(all_logits)
        y_prob = y_prob * weights
        y_prob = y_prob.sum(dim=1)
        y_prob = y_prob / weights.sum(dim=1)
        results = {"logit": torch.logit(y_prob, eps=1e-6), "y_prob": y_prob}

        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            per_image_true = y_true.unsqueeze(1).expand(-1, n_slots, -1)
            per_image_true = per_image_true.reshape(batch_size * n_slots, n_labels)
            per_image_true = per_image_true[flat_mask]
            results["loss"] = self.label_processor.loss(image_logits, per_image_true)
            results["y_true"] = y_true
        return results
