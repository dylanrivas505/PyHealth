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
        images: List with one entry per study. Entry [0] is that study's
            images, shape (n_images, C, H, W).

    Returns:
        padded: All studies stacked, shape (batch, max_images, C, H, W), with
            zero images filling the empty slots.
        mask: Shape (batch, max_images). True for real images, False for padding.
    """
    if len(images) == 0:
        raise ValueError("images is empty: a batch needs at least one study.")
    max_images = 0
    for study in images:
        n = study[0].shape[0]
        if n == 0:
            raise ValueError("A study has no images.")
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
    return padded, mask


class ViewEncoder(nn.Module):
    """ConvNeXt image network that turns each image into a feature map.

    Both models use this same class, so they see images the same way.
    It expects pixels between 0 and 1, which is what the time_image
    processor gives by default. Grey images are copied to 3 channels,
    then normalized with ImageNet's mean and std, because the pretrained
    weights expect that.

    Args:
        backbone: "convnext_tiny" or "convnext_small" from torchvision.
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
        """Turns a batch of images into feature maps.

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
    """Single-view baseline: scores each image alone, then averages per study.

    Each image goes through a ConvNeXt encoder, average pooling and a linear
    layer to get its own scores. A study's probabilities are the average of
    its images' probabilities, the same as the authors' code.

    Args:
        dataset: Sample dataset with an image input that uses the time_image
            processor (one entry per study) and one multilabel output for
            the labels.
        image_key: Name of the image input. Defaults to "images".
        backbone: Which ConvNeXt to use. Defaults to "convnext_tiny".
        pretrained: If True, loads ImageNet weights. Defaults to False.
        dropout: Dropout before the last layer. Defaults to 0.0.

    Examples:
        >>> model = CaMCheXSingleView(dataset, backbone="convnext_tiny")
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
            raise ValueError(f"image_key {image_key} is not an input of the dataset.")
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


class CaMCheXMultiView(BaseModel):
    """Multi-view CaMCheX: combines all of a study's images with a Transformer.

    Frontal and lateral images each go through their own ConvNeXt encoder.
    Each feature map is cut into a grid of tokens, and each token gets a
    learned position and a view embedding. A
    Transformer reads the tokens of every image in the study plus a [CLS]
    token, and a linear layer on [CLS] gives one score per finding. This is
    the image-only part of the paper's model (no clinical text or vitals).

    View dropout (our addition): while training, each image is hidden with
    probability view_dropout, but every study keeps at least one image, so
    the model learns to handle a missing view.

    Args:
        dataset: Sample dataset with a time_image input, a tensor input of
            view codes (1 = frontal, 2 = lateral, 0 = padding) and one
            multilabel output.
        image_key: Name of the image input. Defaults to "images".
        view_key: Name of the view-code input. Defaults to "views".
        backbone: Which ConvNeXt to use. Defaults to "convnext_tiny".
        pretrained: If True, loads ImageNet weights. Defaults to False.
        embed_dim: Token size inside the Transformer. Defaults to 256.
        num_heads: Number of attention heads. Defaults to 4.
        num_layers: Number of Transformer layers. Defaults to 2.
        dropout: Dropout inside the Transformer. Defaults to 0.1.
        view_dropout: Chance of hiding each image while training.
            Defaults to 0.0 (off).

    Examples:
        >>> model = CaMCheXMultiView(dataset, view_dropout=0.3)
        >>> out = model(**batch)
        >>> out["y_prob"].shape
        torch.Size([2, 14])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        image_key: str = "images",
        view_key: str = "views",
        backbone: str = "convnext_tiny",
        pretrained: bool = False,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        view_dropout: float = 0.0,
    ) -> None:
        super().__init__(dataset=dataset)
        if image_key not in self.feature_keys:
            raise ValueError(f"image_key {image_key} is not an input of the dataset.")
        if view_key not in self.feature_keys:
            raise ValueError(f"view_key {view_key} is not an input of the dataset.")
        if view_dropout < 0.0 or view_dropout >= 1.0:
            raise ValueError("view_dropout must be in [0, 1).")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.image_key = image_key
        self.view_key = view_key
        self.label_key = self.label_keys[0]
        self.view_dropout = view_dropout
        self.frontal_encoder = ViewEncoder(backbone=backbone, pretrained=pretrained)
        self.lateral_encoder = ViewEncoder(backbone=backbone, pretrained=pretrained)
        self.project = nn.Conv2d(self.frontal_encoder.out_channels, embed_dim, 1)
        self.position = nn.Parameter(torch.zeros(1, embed_dim, 16, 16))
        self.view_embedding = nn.Embedding(3, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=4 * embed_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, self.label_processor.output_size())
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def drop_views(self, mask: torch.Tensor) -> torch.Tensor:
        """Randomly hides images while training, keeping one per study.

        Args:
            mask: Shape (batch, max_images). True for real images.

        Returns:
            A new mask with some real images switched to False.
        """
        new_mask = mask.clone()
        for i in range(mask.shape[0]):
            real = []
            for j in range(mask.shape[1]):
                if bool(mask[i, j]):
                    real.append(j)
            if len(real) < 2:
                continue
            kept = []
            for j in real:
                if float(torch.rand(1)) < self.view_dropout:
                    new_mask[i, j] = False
                else:
                    kept.append(j)
            if len(kept) == 0:
                k = int(torch.randint(len(real), (1,)))
                new_mask[i, real[k]] = True
        return new_mask

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Encodes every image, combines all views, scores each study.

        Returns:
            logit and y_prob, shape (batch, n_labels). Also loss and y_true
            when the labels are passed in.
        """
        padded, mask = pad_study_images(kwargs[self.image_key])
        views = kwargs[self.view_key].long()
        if tuple(views.shape) != tuple(mask.shape):
            raise ValueError(
                f"views has shape {tuple(views.shape)} but images give "
                f"{tuple(mask.shape)}; each image needs one view code."
            )
        if not torch.equal(views > 0, mask):
            raise ValueError("views must be > 0 exactly where there is an image.")
        padded = padded.to(self.device)
        mask = mask.to(self.device)
        views = views.to(self.device)
        if self.training and self.view_dropout > 0:
            mask = self.drop_views(mask)

        batch_size = padded.shape[0]
        n_slots = padded.shape[1]
        token_maps = [None] * (batch_size * n_slots)
        for view_code in [FRONTAL, LATERAL]:
            if view_code == FRONTAL:
                encoder = self.frontal_encoder
            else:
                encoder = self.lateral_encoder
            chosen = (views == view_code) & mask
            if not bool(chosen.any()):
                continue
            tokens = encoder(padded[chosen])
            tokens = self.project(tokens)
            height = tokens.shape[2]
            width = tokens.shape[3]
            position = nn.functional.interpolate(
                self.position,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            tokens = tokens + position
            tokens = tokens.flatten(2)
            tokens = tokens.transpose(1, 2)
            tokens = tokens + self.view_embedding.weight[view_code]
            flat_chosen = chosen.flatten()
            k = 0
            for slot in range(len(flat_chosen)):
                if bool(flat_chosen[slot]):
                    token_maps[slot] = tokens[k]
                    k = k + 1

        tokens_per_image = None
        for item in token_maps:
            if item is not None:
                tokens_per_image = item.shape[0]
                break
        embed_dim = self.cls_token.shape[2]
        sequence = torch.zeros(
            (batch_size, n_slots * tokens_per_image, embed_dim), device=self.device
        )
        padding = torch.ones(
            (batch_size, n_slots * tokens_per_image),
            dtype=torch.bool,
            device=self.device,
        )
        for i in range(batch_size):
            for j in range(n_slots):
                item = token_maps[i * n_slots + j]
                if item is None:
                    continue
                start = j * tokens_per_image
                end = start + tokens_per_image
                sequence[i, start:end] = item
                padding[i, start:end] = False

        cls = self.cls_token.expand(batch_size, -1, -1)
        sequence = torch.cat([cls, sequence], dim=1)
        cls_padding = torch.zeros((batch_size, 1), dtype=torch.bool, device=self.device)
        padding = torch.cat([cls_padding, padding], dim=1)
        x = self.fusion(sequence, src_key_padding_mask=padding)
        x = x[:, 0]
        x = self.norm(x)
        logit = self.head(x)
        y_prob = torch.sigmoid(logit)
        results = {"logit": logit, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logit, y_true)
            results["y_true"] = y_true
        return results
