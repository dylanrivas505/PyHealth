import os
import shutil
import tempfile
import unittest

import numpy
import torch
from PIL import Image

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models.camchex import (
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
    return (folder, dataset, batch)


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
        self.assertEqual(padded.shape, (2, 3, 1, 32, 32))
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


if __name__ == "__main__":
    unittest.main()
