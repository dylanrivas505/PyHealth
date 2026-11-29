import os
import shutil
import tempfile
import unittest

import numpy
import torch
from PIL import Image

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models.camchex import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CaMCheXMultiView,
    CaMCheXSingleView,
    ViewEncoder,
    pad_study_images,
)


def make_fixture():
    folder = tempfile.mkdtemp()
    paths = []
    for i in range(5):
        path = os.path.join(folder, "img" + str(i) + ".jpg")
        pixels = numpy.random.rand(32, 32) * 255
        pixels = pixels.astype("uint8")
        image = Image.fromarray(pixels)
        image.save(path)
        paths.append(path)
    samples = [
        {
            "patient_id": "p0",
            "images": (paths[0:2], [0.0, 0.0]),
            "views": [1, 2],
            "labels": ["edema"],
        },
        {
            "patient_id": "p1",
            "images": (paths[2:5], [0.0, 0.0, 0.0]),
            "views": [1, 1, 2],
            "labels": ["pneumonia", "edema"],
        },
    ]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={
            "images": ("time_image", {"image_size": 32, "mode": "L"}),
            "views": "tensor",
        },
        output_schema={"labels": "multilabel"},
        dataset_name="camchex_test",
    )
    loader = get_dataloader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    return folder, dataset, batch


def quick_multi_view(dataset, **kwargs):
    with torch.device("meta"):
        model = CaMCheXMultiView(dataset, **kwargs)
    model.to_empty(device="cpu")
    generator = torch.Generator().manual_seed(0)
    block = torch.randn(3_000_000, generator=generator) * 0.02
    offset = 0
    with torch.no_grad():
        for param in model.parameters():
            n = param.numel()
            if offset + n > len(block):
                offset = 0
            param.copy_(block[offset : offset + n].view_as(param))
            offset = offset + 7919
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.fill_(1.0)
                module.bias.fill_(0.0)
            if isinstance(module, ViewEncoder):
                module.mean.copy_(torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
                module.std.copy_(torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
    return model


class TestCaMCheXSingleView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.folder, cls.dataset, cls.batch = make_fixture()
        cls.model = CaMCheXSingleView(cls.dataset, backbone="convnext_tiny")
        with torch.no_grad():
            cls.model(**cls.batch)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_pad_study_images(self):
        padded, mask = pad_study_images(self.batch["images"])
        self.assertEqual(tuple(padded.shape), (2, 3, 1, 32, 32))
        self.assertEqual(mask.tolist(), [[True, True, False], [True, True, True]])
        self.assertEqual(float(padded[0, 2].abs().sum()), 0.0)

    def test_encoder_shape(self):
        with torch.no_grad():
            out = self.model.encoder(torch.zeros(2, 1, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 768, 2, 2))

    def test_encoder_normalizes_like_imagenet(self):
        encoder = self.model.encoder
        grey = torch.rand(1, 1, 32, 32)
        mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        by_hand = grey.repeat(1, 3, 1, 1)
        by_hand = by_hand - mean
        by_hand = by_hand / std
        with torch.no_grad():
            torch.testing.assert_close(encoder(grey), encoder.features(by_hand))

    def test_forward_outputs(self):
        self.model.eval()
        with torch.no_grad():
            out = self.model(**self.batch)
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(tuple(out["y_prob"].shape), (2, 2))
        self.assertTrue(bool((out["y_prob"] >= 0).all()))
        self.assertTrue(bool((out["y_prob"] <= 1).all()))
        self.assertEqual(out["loss"].dim(), 0)

    def test_study_prob_is_mean_of_image_probs(self):
        self.model.eval()
        with torch.no_grad():
            out = self.model(**self.batch)
            x = self.batch["images"][0][0]
            x = self.model.encoder(x)
            x = self.model.pool(x)
            x = x.flatten(1)
            x = self.model.head(x)
            x = torch.sigmoid(x)
        torch.testing.assert_close(out["y_prob"][0], x.mean(dim=0))

    def test_padding_does_not_change_result(self):
        self.model.eval()
        with torch.no_grad():
            alone = self.model(images=[self.batch["images"][0]])
            together = self.model(**self.batch)
        torch.testing.assert_close(alone["y_prob"][0], together["y_prob"][0])

    def test_gradients_flow(self):
        self.model.train()
        self.model.zero_grad()
        out = self.model(**self.batch)
        out["loss"].backward()
        grad = self.model.head.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_bad_backbone(self):
        with self.assertRaises(ValueError):
            ViewEncoder("resnet18")

    def test_empty_batch(self):
        with self.assertRaises(ValueError):
            pad_study_images([])


class TestCaMCheXMultiView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.folder, cls.dataset, cls.batch = make_fixture()
        cls.model = quick_multi_view(
            cls.dataset, embed_dim=32, num_heads=2, num_layers=1
        )
        with torch.no_grad():
            cls.model(**cls.batch)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_forward_outputs(self):
        self.model.eval()
        with torch.no_grad():
            out = self.model(**self.batch)
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(tuple(out["logit"].shape), (2, 2))
        self.assertEqual(out["loss"].dim(), 0)

    def test_padding_does_not_change_result(self):
        self.model.eval()
        with torch.no_grad():
            alone = self.model(
                images=[self.batch["images"][0]], views=self.batch["views"][0:1, 0:2]
            )
            together = self.model(**self.batch)
        torch.testing.assert_close(alone["y_prob"][0], together["y_prob"][0])

    def test_view_order_matters(self):
        self.model.eval()
        swapped = self.batch["views"].clone()
        swapped[0, 0] = 2
        swapped[0, 1] = 1
        with torch.no_grad():
            normal = self.model(**self.batch)
            other = self.model(
                images=self.batch["images"], views=swapped, labels=self.batch["labels"]
            )
        self.assertFalse(torch.allclose(normal["y_prob"][0], other["y_prob"][0]))

    def test_gradients_reach_both_encoders(self):
        encoders = [self.model.frontal_encoder, self.model.lateral_encoder]
        for encoder in encoders:
            for param in encoder.parameters():
                param.requires_grad_(False)
            for param in encoder.features[-1].parameters():
                param.requires_grad_(True)
        self.model.train()
        self.model.zero_grad()
        out = self.model(**self.batch)
        out["loss"].backward()
        for encoder in encoders:
            grad = encoder.features[-1][0].block[0].weight.grad
            self.assertGreater(float(grad.abs().sum()), 0.0)
        for encoder in encoders:
            for param in encoder.parameters():
                param.requires_grad_(True)

    def test_view_dropout_keeps_one_image(self):
        model = self.model
        model.view_dropout = 0.99
        mask = torch.tensor([[True, True, False], [True, True, True]])
        for _ in range(20):
            kept = model.drop_views(mask)
            self.assertEqual(kept.sum(dim=1).min().item(), 1)
            self.assertFalse(bool((kept & ~mask).any()))
        model.view_dropout = 0.0

    def test_view_dropout_off_in_eval(self):
        model = self.model
        model.view_dropout = 0.9
        model.eval()
        with torch.no_grad():
            first = model(**self.batch)["y_prob"]
            second = model(**self.batch)["y_prob"]
        model.view_dropout = 0.0
        torch.testing.assert_close(first, second)

    def test_mismatched_views_raise(self):
        with self.assertRaises(ValueError):
            self.model(images=self.batch["images"], views=self.batch["views"][:, :2])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            CaMCheXMultiView(self.dataset, view_dropout=1.0)
        with self.assertRaises(ValueError):
            CaMCheXMultiView(self.dataset, embed_dim=30, num_heads=4)


if __name__ == "__main__":
    unittest.main()
