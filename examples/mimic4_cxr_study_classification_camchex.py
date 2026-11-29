"""CaMCheX on MIMIC-CXR-JPG: single-view vs multi-view vs multi-view + view dropout.

Paper: Sloan, Simpson and Mirmehdi, "Clinically-aligned Multi-modal Chest X-ray
Classification", ML4H 2025. https://proceedings.mlr.press/v297/sloan26a.html
Authors' code: https://github.com/phillipSloan/CaMCheX (this is an image-only
re-implementation; scores are not directly comparable with the full model's).

What it does
    1. Loads MIMIC-CXR-JPG (metadata, chexpert, split) with MIMIC4CXRDataset.
    2. Builds one sample per study with MIMICCXRStudyClassification.
    3. Trains three models on the official train split, picks the best epoch
       on validate, and scores the test split twice: with all views, and with
       frontal views only (the "missing lateral view" test).
    4. Prints one results table (macro mAP = pr_auc_macro, macro AUROC).

Ablations (the rows of the table)
    - single_view: CaMCheXSingleView, each image alone, averaged per study.
    - multi_view: CaMCheXMultiView, frontal + lateral encoders fused.
    - multi_view_dropout: same, with view dropout 0.3 while training (our
      extension, not in the paper).
    Change --backbone (convnext_tiny / convnext_small) or --image_size for the
    model-capacity ablation.

Run
    python examples/mimic4_cxr_study_classification_camchex.py --synthetic
    python examples/mimic4_cxr_study_classification_camchex.py \
        --root /data/mimic-cxr-jpg/2.1.0 --image_size 224 --epochs 5 --pretrained

``--synthetic`` writes a tiny fake MIMIC-CXR folder (random pixels), so the
script can be checked without credentialed data. Its scores mean nothing.
"""

import argparse
import csv
import gzip
import os
import tempfile

import numpy
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from pyhealth.datasets import MIMIC4CXRDataset, SampleDataset, get_dataloader
from pyhealth.models import CaMCheXMultiView, CaMCheXSingleView
from pyhealth.tasks import MIMICCXRStudyClassification
from pyhealth.trainer import Trainer

SPLIT_CYCLE = ["train", "train", "train", "validate", "test"]

LABEL_COLUMNS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]


def write_gz_csv(path: str, header: list[str], rows: list[list]) -> None:
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def make_synthetic_root(root: str, n_patients: int = 30, seed: int = 0) -> str:
    rng = numpy.random.default_rng(seed)
    view_sets = [["PA", "LATERAL"], ["AP"], ["PA", "LATERAL", "LATERAL"], ["PA"]]
    meta_rows = []
    label_rows = []
    split_rows = []
    for p in range(n_patients):
        subject_id = str(10000000 + p)
        split = SPLIT_CYCLE[p % len(SPLIT_CYCLE)]
        study_id = str(50000000 + p)
        views = view_sets[p % len(view_sets)]
        folder = os.path.join(root, "files", "p10", "p" + subject_id, "s" + study_id)
        os.makedirs(folder, exist_ok=True)
        for i in range(len(views)):
            dicom_id = study_id + "-" + str(i)
            pixels = rng.random((64, 64)) * 255
            pixels = pixels.astype("uint8")
            image = Image.fromarray(pixels)
            image.save(os.path.join(folder, dicom_id + ".jpg"))
            meta_rows.append(
                [
                    dicom_id,
                    subject_id,
                    study_id,
                    "CHEST",
                    views[i],
                    64,
                    64,
                    "21500101",
                    "120000.000",
                    "",
                    "",
                    "",
                ]
            )
            split_rows.append([dicom_id, study_id, subject_id, split])
        label_row = [subject_id, study_id]
        for j in range(len(LABEL_COLUMNS)):
            if rng.random() < 0.3:
                label_row.append("1.0")
            else:
                label_row.append("")
        label_rows.append(label_row)
    write_gz_csv(
        os.path.join(root, "mimic-cxr-2.0.0-metadata.csv.gz"),
        [
            "dicom_id",
            "subject_id",
            "study_id",
            "PerformedProcedureStepDescription",
            "ViewPosition",
            "Rows",
            "Columns",
            "StudyDate",
            "StudyTime",
            "ProcedureCodeSequence_CodeMeaning",
            "ViewCodeSequence_CodeMeaning",
            "PatientOrientationCodeSequence_CodeMeaning",
        ],
        meta_rows,
    )
    write_gz_csv(
        os.path.join(root, "mimic-cxr-2.0.0-chexpert.csv.gz"),
        ["subject_id", "study_id"] + LABEL_COLUMNS,
        label_rows,
    )
    write_gz_csv(
        os.path.join(root, "mimic-cxr-2.0.0-split.csv.gz"),
        ["dicom_id", "study_id", "subject_id", "split"],
        split_rows,
    )
    return root


def split_samples(
    samples: SampleDataset, max_train: int | None = None
) -> dict[str, SampleDataset]:
    indices = {"train": [], "validate": [], "test": []}
    for i in range(len(samples)):
        split = samples[i]["split"]
        if split == "train" and max_train is not None:
            if len(indices["train"]) >= max_train:
                continue
        if split in indices:
            indices[split].append(i)
    parts = {}
    for name in indices:
        parts[name] = samples.subset(indices[name])
    return parts


def study_scores(trainer: Trainer, loader: DataLoader) -> tuple[float, float, int]:
    y_true, y_prob, _ = trainer.inference(loader)
    ap_values = []
    auc_values = []
    for k in range(y_true.shape[1]):
        positives = y_true[:, k].sum()
        if positives == 0 or positives == y_true.shape[0]:
            continue
        ap_values.append(average_precision_score(y_true[:, k], y_prob[:, k]))
        auc_values.append(roc_auc_score(y_true[:, k], y_prob[:, k]))
    mean_ap = float(numpy.mean(ap_values))
    mean_auc = float(numpy.mean(auc_values))
    return mean_ap, mean_auc, len(ap_values)


def build_model(
    name: str, samples: SampleDataset, args: argparse.Namespace
) -> CaMCheXSingleView | CaMCheXMultiView:
    # Paper's baseline: each image is scored alone, then averaged per study.
    if name == "single_view":
        return CaMCheXSingleView(
            samples, backbone=args.backbone, pretrained=args.pretrained
        )
    # Paper's model: one encoder for frontal images, one for lateral, fused.
    if name == "multi_view":
        return CaMCheXMultiView(
            samples, backbone=args.backbone, pretrained=args.pretrained
        )
    # Our extension (not in the paper): hide each image with probability 0.3
    # while training, so the model learns to handle a missing view.
    if name == "multi_view_dropout":
        return CaMCheXMultiView(
            samples,
            backbone=args.backbone,
            pretrained=args.pretrained,
            view_dropout=0.3,
        )
    raise ValueError("unknown model " + name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--cache_dir",
        default=None,
        help="Keep processed MIMIC copies in your own storage.",
    )
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--backbone", default="convnext_tiny")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_train", type=int, default=None)
    parser.add_argument("--models", default="single_view,multi_view,multi_view_dropout")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.synthetic:
        root = make_synthetic_root(tempfile.mkdtemp())
    elif args.root is None:
        raise SystemExit("Give --root or --synthetic.")
    else:
        root = args.root

    dataset = MIMIC4CXRDataset(
        root=root, tables=["metadata", "chexpert", "split"], cache_dir=args.cache_dir
    )
    all_views = dataset.set_task(
        MIMICCXRStudyClassification(image_size=args.image_size)
    )
    # The same studies with front views only, for the missing-side-view test.
    frontal = dataset.set_task(
        MIMICCXRStudyClassification(image_size=args.image_size, frontal_only=True)
    )
    parts = split_samples(all_views, args.max_train)
    frontal_test = split_samples(frontal)["test"]
    print(
        "studies: train",
        len(parts["train"]),
        "validate",
        len(parts["validate"]),
        "test",
        len(parts["test"]),
        "test (frontal only)",
        len(frontal_test),
    )

    # Ablation: every model gets the same split, seed, epochs and learning
    # rate, so the model is the only thing that changes between rows. Each one
    # is scored twice on the test set, with all views and with front views only,
    # to see how much each model drops when the lateral view is missing.
    results = []
    for name in args.models.split(","):
        torch.manual_seed(args.seed)
        model = build_model(name, all_views, args)
        train_loader = get_dataloader(
            parts["train"], batch_size=args.batch_size, shuffle=True, seed=args.seed
        )
        val_loader = get_dataloader(parts["validate"], batch_size=args.batch_size)
        test_loader = get_dataloader(parts["test"], batch_size=args.batch_size)
        frontal_loader = get_dataloader(frontal_test, batch_size=args.batch_size)
        trainer = Trainer(
            model=model, metrics=["pr_auc_macro", "roc_auc_macro"], enable_logging=False
        )
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            epochs=args.epochs,
            optimizer_params={"lr": args.lr},
            weight_decay=1e-4,
            monitor="pr_auc_macro",
        )
        ap_all, auc_all, n_all = study_scores(trainer, test_loader)
        ap_front, auc_front, _ = study_scores(trainer, frontal_loader)
        results.append([name, ap_all, auc_all, ap_front, auc_front, n_all])

    print()
    header = "model                 mAP(all)  AUROC(all)"
    header = header + "  mAP(frontal)  AUROC(frontal)  labels"
    print(header)
    for row in results:
        print(
            f"{row[0]:<20}  {row[1]:.3f}     {row[2]:.3f}       {row[3]:.3f}"
            f"         {row[4]:.3f}           {row[5]}"
        )


if __name__ == "__main__":
    main()
