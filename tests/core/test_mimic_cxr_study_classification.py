import unittest
from datetime import datetime

import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks.mimic_cxr_study_classification import (
    CHEXPERT_LABELS,
    MIMICCXRStudyClassification,
)


def make_patient(include_split=True):
    t = datetime(2150, 1, 1)
    images = [
        ("s1", "d1", "LATERAL"),
        ("s1", "d2", "PA"),
        ("s2", "d3", "AP"),
        ("s2", "d4", "LL"),
        ("s2", "d5", "LATERAL"),
        ("s2", "d6", "PA"),
        ("s2", "d7", "PA"),
        ("s3", "d8", "LATERAL"),
        ("s3", "d9", "SWIMMERS"),
        ("s4", "d10", "PA"),
    ]
    rows = []
    for k in range(len(images)):
        study_id, dicom_id, view = images[k]
        row = {
            "event_type": "metadata",
            "metadata/study_id": study_id,
            "metadata/dicom_id": dicom_id,
            "metadata/viewposition": view,
            "metadata/image_path": "/x/" + dicom_id + ".jpg",
        }
        rows.append(row)
        if include_split:
            rows.append(
                {
                    "event_type": "split",
                    "split/dicom_id": dicom_id,
                    "split/split": "train",
                }
            )
    label_values = {
        "s1": {"edema": "1.0", "pneumonia": "-1.0"},
        "s2": {"cardiomegaly": "1.0", "edema": "0.0"},
        "s3": {"no finding": "1.0"},
    }
    for study_id in label_values:
        row = {"event_type": "chexpert", "chexpert/study_id": study_id}
        for name in CHEXPERT_LABELS:
            row["chexpert/" + name] = label_values[study_id].get(name, "")
        rows.append(row)
    columns = [
        "metadata/study_id",
        "metadata/dicom_id",
        "metadata/viewposition",
        "metadata/image_path",
        "chexpert/study_id",
    ]
    if include_split:
        columns.append("split/dicom_id")
        columns.append("split/split")
    for name in CHEXPERT_LABELS:
        columns.append("chexpert/" + name)
    table = {"patient_id": [], "event_type": [], "timestamp": [], "_source_row": []}
    for column in columns:
        table[column] = []
    for k in range(len(rows)):
        table["patient_id"].append("p1")
        table["event_type"].append(rows[k]["event_type"])
        table["timestamp"].append(t)
        table["_source_row"].append(k)
        for column in columns:
            table[column].append(rows[k].get(column))
    return Patient(patient_id="p1", data_source=pl.DataFrame(table))


class TestMIMICCXRStudyClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patient = make_patient()
        task = MIMICCXRStudyClassification()
        cls.samples = task(cls.patient)
        cls.by_study = {}
        for sample in cls.samples:
            cls.by_study[sample["study_id"]] = sample

    def test_one_sample_per_labeled_study(self):
        self.assertEqual(sorted(self.by_study), ["s1", "s2", "s3"])

    def test_frontal_first_then_lateral(self):
        sample = self.by_study["s1"]
        self.assertEqual(sample["images"][0], ["/x/d2.jpg", "/x/d1.jpg"])
        self.assertEqual(sample["views"], [1, 2])

    def test_times_all_zero(self):
        self.assertEqual(self.by_study["s1"]["images"][1], [0.0, 0.0])

    def test_max_images_cap(self):
        sample = self.by_study["s2"]
        self.assertEqual(len(sample["images"][0]), 4)
        self.assertEqual(sample["views"], [1, 1, 1, 2])

    def test_unknown_view_dropped(self):
        self.assertEqual(self.by_study["s3"]["views"], [2])

    def test_uncertain_as_negative_by_default(self):
        self.assertEqual(self.by_study["s1"]["labels"], ["edema"])

    def test_frontal_only(self):
        task = MIMICCXRStudyClassification(frontal_only=True)
        studies = []
        for sample in task(self.patient):
            studies.append(sample["study_id"])
            for view in sample["views"]:
                self.assertEqual(view, 1)
        self.assertEqual(studies, ["s1", "s2"])

    def test_split_and_schema(self):
        self.assertEqual(self.by_study["s1"]["split"], "train")
        task = MIMICCXRStudyClassification(image_size=64)
        self.assertEqual(task.input_schema["images"][1]["image_size"], 64)
        self.assertEqual(task.output_schema["labels"][1]["labels"], CHEXPERT_LABELS)

    def test_works_without_split_table(self):
        task = MIMICCXRStudyClassification()
        samples = task(make_patient(include_split=False))
        self.assertEqual(len(samples), 3)
        for sample in samples:
            self.assertEqual(sample["split"], "unknown")

    def test_bad_max_images(self):
        with self.assertRaises(ValueError):
            MIMICCXRStudyClassification(max_images=0)


if __name__ == "__main__":
    unittest.main()
