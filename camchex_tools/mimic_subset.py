"""Helper for running on a subset of MIMIC-CXR-JPG (not part of the PR).

Step 1 (before downloading images):
    python mimic_subset.py urls --root <folder with the CSVs>
    Writes urls.txt: the image links for a subset of studies, picked from the
    official train / validate / test split.

Step 2 (after downloading the images listed in urls.txt):
    python mimic_subset.py filter --root <same folder>
    Keeps a backup of the full metadata file, then rewrites
    mimic-cxr-2.0.0-metadata.csv.gz with only the images found on disk, so
    PyHealth never looks for an image that was not downloaded.
"""

import argparse
import os
import shutil

import pandas as pd

BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.0.0/"
METADATA = "mimic-cxr-2.0.0-metadata.csv.gz"
BACKUP = "mimic-cxr-2.0.0-metadata-full.csv.gz"
SPLIT = "mimic-cxr-2.0.0-split.csv.gz"


def image_relative_path(subject_id, study_id, dicom_id):
    folder = "p" + subject_id[:2]
    return os.path.join(
        "files", folder, "p" + subject_id, "s" + study_id, dicom_id + ".jpg"
    )


def write_urls(root, n_train, n_validate, n_test):
    wanted = {"train": n_train, "validate": n_validate, "test": n_test}
    chosen = {"train": set(), "validate": set(), "test": set()}

    split = pd.read_csv(os.path.join(root, SPLIT), dtype=str)
    for row in split.itertuples(index=False):
        name = row.split
        if name not in wanted:
            continue
        if len(chosen[name]) < wanted[name]:
            chosen[name].add(row.study_id)

    all_chosen = set()
    for name in chosen:
        for study_id in chosen[name]:
            all_chosen.add(study_id)

    metadata = pd.read_csv(os.path.join(root, METADATA), dtype=str)
    count = 0
    with open(os.path.join(root, "urls.txt"), "w") as out:
        for row in metadata.itertuples(index=False):
            if row.study_id not in all_chosen:
                continue
            path = image_relative_path(row.subject_id, row.study_id, row.dicom_id)
            out.write(BASE_URL + path.replace(os.sep, "/") + "\n")
            count = count + 1

    for name in chosen:
        print(name, "studies:", len(chosen[name]))
    print("images to download:", count)
    print("wrote", os.path.join(root, "urls.txt"))


def filter_metadata(root):
    full_path = os.path.join(root, BACKUP)
    if not os.path.exists(full_path):
        shutil.copy(os.path.join(root, METADATA), full_path)
        print("backed up the full metadata to", BACKUP)

    metadata = pd.read_csv(full_path, dtype=str)
    keep = []
    for i in range(len(metadata)):
        row = metadata.iloc[i]
        path = image_relative_path(row["subject_id"], row["study_id"], row["dicom_id"])
        if os.path.exists(os.path.join(root, path)):
            keep.append(i)

    subset = metadata.iloc[keep]
    subset.to_csv(os.path.join(root, METADATA), index=False, compression="gzip")
    print("images on disk:", len(subset), "of", len(metadata))
    print("studies on disk:", subset["study_id"].nunique())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["urls", "filter"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--validate", type=int, default=500)
    parser.add_argument("--test", type=int, default=2000)
    args = parser.parse_args()
    if args.mode == "urls":
        write_urls(args.root, args.train, args.validate, args.test)
    else:
        filter_metadata(args.root)


if __name__ == "__main__":
    main()
