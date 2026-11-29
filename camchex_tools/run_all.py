"""One script that checks, tests, trains and reports on the CaMCheX project.

Keep this file OUTSIDE the PyHealth folder so it is never committed, for
example in Documents\\camchex_tools\\run_all.py. It needs matplotlib:
    pip install matplotlib

Run (from anywhere, with the pyhealth conda environment active):
    Quick (checks + tests only, about 2 min):
        python run_all.py --repo C:\\Users\\you\\Documents\\PyHealth --quick
    Everything on fake data (about 10-15 min on a laptop CPU):
        python run_all.py --repo <PyHealth folder>
    Practice data (Indiana in MIMIC layout):
        python run_all.py --repo <PyHealth folder> --data indiana --root <folder>
            --pretrained --two_stage --epochs 3 --image_size 128
    Real MIMIC (credentialed teammate, GPU):
        python run_all.py --repo <PyHealth folder> --data mimic --root <folder>
            --pretrained --two_stage --epochs 5 --seeds 0,1,2

What it does, in order
    1. Environment: Python, PyTorch, GPU, git branch and commit.
    2. Rubric checks: required files, exports, docs index, paper link,
       docstrings, type hints, black and the 88-character limit, example
       name and docstring, and no extra files in git.
    3. Tests: runs all 27 tests and records each one's result and time.
    4. Data: studies per split, images per study, views, label counts.
    5. Experiments: trains every model for every seed, scores the test set
       with all views and with frontal views only, per label and overall.
    6. Figures: charts for the slides and video.
    7. Requirements: every rubric item (with points) and every promise in our
       proposal, checked automatically where possible. Manual items (video,
       forms, Gradescope) are read from manual_checklist.txt, and the PR text
       from PR_DESCRIPTION.md; both live next to the results folders.
    8. Writes REPORT.md and report.html (open this one) plus CSV tables and
       ready-to-paste text for the example docstring, the PR and the slides.

Everything goes into one new results folder; nothing is written in the repo.
"""

import argparse
import base64
import csv
import datetime
import importlib.util
import logging
import os
import platform
import re
import ast
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree

REQUIRED_FILES = [
    "pyhealth/models/camchex.py",
    "pyhealth/tasks/mimic_cxr_study_classification.py",
    "pyhealth/models/__init__.py",
    "pyhealth/tasks/__init__.py",
    "docs/api/models/pyhealth.models.CaMCheX.rst",
    "docs/api/tasks/pyhealth.tasks.MIMICCXRStudyClassification.rst",
    "docs/api/models.rst",
    "docs/api/tasks.rst",
    "tests/core/test_camchex.py",
    "tests/core/test_mimic_cxr_study_classification.py",
    "examples/mimic4_cxr_study_classification_camchex.py",
]
CODE_FILES = [
    "pyhealth/models/camchex.py",
    "pyhealth/tasks/mimic_cxr_study_classification.py",
]
TEST_FILES = [
    "tests/core/test_camchex.py",
    "tests/core/test_mimic_cxr_study_classification.py",
]
EXAMPLE = "examples/mimic4_cxr_study_classification_camchex.py"
PAPER_LINK = "proceedings.mlr.press/v297/sloan26a"
REAL_DATA_HINTS = ["physionet.org", "mimic-cxr-jpg", "/content/", "NLMCXR"]
MODEL_NAMES = ["single_view", "multi_view", "multi_view_dropout"]
NICE_NAMES = {
    "single_view": "Single-view",
    "multi_view": "Multi-view",
    "multi_view_dropout": "Multi-view + view dropout",
}
# The paper's reported numbers (CXR-LT 2023, built from MIMIC-CXR), for context.
PAPER = {"single_view": [0.346, 0.837], "multi_view": [0.392, 0.859]}


# ---------------------------------------------------------------- helpers


def run(command, cwd):
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    return result.returncode, result.stdout + result.stderr


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def markdown_table(header, rows):
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    separator = []
    for _ in header:
        separator.append("---")
    lines.append("| " + " | ".join(separator) + " |")
    for row in rows:
        cells = []
        for value in row:
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def html_table(header, rows):
    parts = ["<table><tr>"]
    for name in header:
        parts.append("<th>" + escape(str(name)) + "</th>")
    parts.append("</tr>")
    for row in rows:
        parts.append("<tr>")
        for value in row:
            text = escape(str(value))
            if text == "PASS":
                text = "<span class='pass'>PASS</span>"
            if text == "FAIL":
                text = "<span class='fail'>FAIL</span>"
            if text == "WARN":
                text = "<span class='warn'>WARN</span>"
            if text == "TODO":
                text = "<span class='todo'>TODO</span>"
            if text == "DONE":
                text = "<span class='pass'>DONE</span>"
            parts.append("<td>" + text + "</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def escape(text):
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    return text


def mean_and_std(values):
    if len(values) == 0:
        return float("nan"), float("nan")
    total = 0.0
    for v in values:
        total = total + v
    mean = total / len(values)
    if len(values) == 1:
        return mean, 0.0
    squared = 0.0
    for v in values:
        squared = squared + (v - mean) ** 2
    std = (squared / (len(values) - 1)) ** 0.5
    return mean, std


def fmt(mean, std, n_seeds):
    if n_seeds > 1:
        return f"{mean:.3f} ± {std:.3f}"
    return f"{mean:.3f}"


class Report:
    """Collects every section, then writes REPORT.md and report.html."""

    def __init__(self, out):
        self.out = out
        self.sections = []
        self.checks = []
        self.state = {}
        self.requirements = []

    def check(self, area, name, ok, detail="", warn_only=False):
        if ok:
            status = "PASS"
        elif warn_only:
            status = "WARN"
        else:
            status = "FAIL"
        self.checks.append([area, name, status, detail])
        print(f"  {status}  {name} {detail}")

    def add(self, title, markdown, html):
        self.sections.append([title, markdown, html])

    def figure(self, title, filename, caption):
        md = f"![{title}](figures/{filename})\n\n{caption}"
        path = os.path.join(self.out, "figures", filename)
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        html = (
            f"<figure><img alt='{escape(title)}' src='data:image/png;base64,{data}'>"
            f"<figcaption>{escape(caption)}</figcaption></figure>"
        )
        self.add(title, md, html)

    def counts(self):
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for row in self.checks:
            counts[row[2]] = counts[row[2]] + 1
        return counts


# ---------------------------------------------------------------- 1 environment


def stage_environment(args, report):
    print("\n1. Environment")
    import torch

    rows = []
    rows.append(["Date", datetime.datetime.now().strftime("%Y-%m-%d %H:%M")])
    rows.append(["Python", platform.python_version()])
    rows.append(["PyTorch", torch.__version__])
    if torch.cuda.is_available():
        rows.append(["GPU", torch.cuda.get_device_name(0)])
    else:
        rows.append(["GPU", "none (CPU only)"])
    rows.append(["Operating system", platform.platform()])
    code, branch = run(["git", "branch", "--show-current"], args.repo)
    code, commit = run(["git", "log", "-1", "--format=%h %s"], args.repo)
    rows.append(["Git branch", branch.strip()])
    rows.append(["Last commit", commit.strip()])
    rows.append(["Data", args.data])
    rows.append(["Settings", settings_text(args)])
    for row in rows:
        print("  " + row[0] + ": " + row[1])
    write_csv(os.path.join(report.out, "environment.csv"), ["item", "value"], rows)
    report.add(
        "Environment",
        markdown_table(["Item", "Value"], rows),
        html_table(["Item", "Value"], rows),
    )
    report.check(
        "Environment",
        "on branch camchex-team (or camchex-ref for the MIMIC run)",
        branch.strip() in ["camchex-team", "camchex-ref"],
        "(" + branch.strip() + ")",
        True,
    )


def settings_text(args):
    text = f"image {args.image_size} px, {args.epochs} epochs, batch {args.batch_size}"
    text = text + f", lr {args.lr}, seeds {args.seeds}, backbone {args.backbone}"
    if args.pretrained:
        text = text + ", ImageNet weights"
    if args.two_stage:
        text = text + ", two-stage"
    if args.max_train is not None:
        text = text + f", max {args.max_train} train studies"
    return text


# ---------------------------------------------------------------- 2 rubric checks


def stage_checks(args, report):
    print("\n2. Rubric checks")
    repo = args.repo
    area = "Files"
    for path in REQUIRED_FILES:
        report.check(area, path, os.path.exists(os.path.join(repo, path)))

    area = "Registration"
    text = read(repo, "pyhealth/models/__init__.py")
    report.check(area, "models/__init__.py exports the models", "CaMCheXSingleView" in text)
    text = read(repo, "pyhealth/tasks/__init__.py")
    report.check(
        area, "tasks/__init__.py exports the task", "MIMICCXRStudyClassification" in text
    )
    text = read(repo, "docs/api/models.rst")
    report.check(area, "docs/api/models.rst lists the page", "pyhealth.models.CaMCheX" in text)
    text = read(repo, "docs/api/tasks.rst")
    report.check(
        area,
        "docs/api/tasks.rst lists the page",
        "pyhealth.tasks.MIMICCXRStudyClassification" in text,
    )
    text = read(repo, EXAMPLE)
    report.check(area, "example script links the paper", PAPER_LINK in text)

    area = "Documentation"
    for path in CODE_FILES:
        missing_docs, missing_hints = docstring_and_hint_gaps(read(repo, path))
        report.check(area, path + " has docstrings", len(missing_docs) == 0, str(missing_docs))
        report.check(area, path + " has type hints", len(missing_hints) == 0, str(missing_hints))
        report.check(area, path + " uses Google style (Args:)", "Args:" in read(repo, path))

    area = "Style"
    files = []
    for path in CODE_FILES:
        files.append(path)
    for path in TEST_FILES:
        files.append(path)
    files.append(EXAMPLE)
    code, output = run([sys.executable, "-m", "black", "--check", "-l", "88"] + files, repo)
    if "No module named black" in output:
        report.check(area, "black --check -l 88", False, "pip install black", True)
    else:
        report.check(area, "black --check -l 88 (5 Python files)", code == 0)
    long_lines = []
    bad_names = []
    for path in files:
        lines = read(repo, path).split("\n")
        for i in range(len(lines)):
            if len(lines[i]) > 88:
                long_lines.append(path + ":" + str(i + 1))
        tree = ast.parse(read(repo, path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if re.match(r"^[A-Z][A-Za-z0-9]*$", node.name) is None:
                    bad_names.append(node.name)
            if isinstance(node, ast.FunctionDef):
                if node.name in ["setUp", "tearDown", "setUpClass", "tearDownClass"]:
                    continue
                if re.match(r"^_{0,2}[a-z][a-z0-9_]*_{0,2}$", node.name) is None:
                    bad_names.append(node.name)
    report.check(area, "no line over 88 characters", len(long_lines) == 0, str(long_lines))
    report.check(
        area, "snake_case functions, PascalCase classes", len(bad_names) == 0, str(bad_names)
    )

    area = "Tests"
    for path in TEST_FILES:
        text = read(repo, path)
        found = []
        for hint in REAL_DATA_HINTS:
            if hint in text:
                found.append(hint)
        report.check(area, path + " uses synthetic data only", len(found) == 0, str(found))
        uses_temp = "tempfile" in text or "TemporaryDirectory" in text
        writes_files = ".save(" in text or "open(" in text or "to_csv(" in text
        if writes_files:
            report.check(area, path + " writes files only in temporary folders", uses_temp)
        else:
            report.check(area, path + " builds data in memory (no files to clean up)", True)

    area = "Example"
    name_ok = re.match(r"^examples/[a-z0-9]+_[a-z0-9_]+_[a-z0-9]+\.py$", EXAMPLE)
    report.check(
        area, "name is examples/{dataset}_{task_name}_{model}.py", name_ok is not None
    )
    doc = ast.get_docstring(ast.parse(read(repo, EXAMPLE)))
    if doc is None:
        doc = ""
    report.check(area, "docstring has a Results section", "Results" in doc, "", True)
    report.check(area, "results table has no blanks left", "0.___" not in doc, "", True)

    area = "Git"
    code, status = run(["git", "status", "--porcelain", "--untracked-files=all"], repo)
    code2, committed = run(["git", "diff", "--name-only", "upstream/master...HEAD"], repo)
    changed = []
    for line in status.split("\n"):
        if line.strip() != "":
            changed.append(line[3:].strip().strip('"'))
    if code2 == 0:
        for line in committed.split("\n"):
            if line.strip() != "":
                changed.append(line.strip())
    extra = []
    for path in changed:
        normalized = path.replace("\\", "/")
        if normalized.startswith("camchex_tools/"):
            continue
        if normalized not in REQUIRED_FILES and normalized not in extra:
            extra.append(normalized)
    report.check(area, "no extra files in the PR", len(extra) == 0, str(extra))
    if code2 != 0:
        report.check(
            area, "compared with upstream/master", False, "run: git fetch upstream", True
        )


def read(repo, path):
    with open(os.path.join(repo, path), encoding="utf-8") as f:
        return f.read()


def docstring_and_hint_gaps(source):
    tree = ast.parse(source)
    missing_docs = []
    missing_hints = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if ast.get_docstring(node) is None:
                missing_docs.append(node.name)
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_") and node.name != "__init__":
                continue
            if node.name != "__init__" and ast.get_docstring(node) is None:
                missing_docs.append(node.name)
            for arg in node.args.args:
                if arg.arg in ["self", "cls"]:
                    continue
                if arg.annotation is None:
                    missing_hints.append(node.name + "(" + arg.arg + ")")
            if node.args.kwarg is not None and node.args.kwarg.annotation is None:
                missing_hints.append(node.name + "(**" + node.args.kwarg.arg + ")")
            if node.returns is None:
                missing_hints.append(node.name + " return")
    return missing_docs, missing_hints


# ---------------------------------------------------------------- 3 tests


def stage_tests(args, report):
    print("\n3. Tests")
    xml_path = os.path.join(report.out, "tests_junit.xml")
    command = [sys.executable, "-m", "pytest"] + TEST_FILES
    command = command + ["-q", "-p", "no:cacheprovider", "--junitxml", xml_path]
    code, output = run(command, args.repo)
    with open(os.path.join(report.out, "tests_output.txt"), "w") as f:
        f.write(output)
    rows = []
    passed = 0
    slow = []
    if os.path.exists(xml_path):
        tree = ElementTree.parse(xml_path)
        for case in tree.iter("testcase"):
            status = "PASS"
            for child in case:
                if child.tag in ["failure", "error"]:
                    status = "FAIL"
                if child.tag == "skipped":
                    status = "WARN"
            seconds = float(case.get("time", "0"))
            short_class = case.get("classname").split(".")[-1]
            rows.append([short_class, case.get("name"), status, f"{seconds:.3f}"])
            if status == "PASS":
                passed = passed + 1
            if seconds >= 1.0:
                slow.append(case.get("name") + f" {seconds:.2f}s")
    report.check("Tests", f"all tests pass ({passed} of {len(rows)})", code == 0 and len(rows) > 0)
    report.check("Tests", "27 tests found", len(rows) == 27, f"({len(rows)})", True)
    report.check("Tests", "every test under 1 s", len(slow) == 0, str(slow))
    report.state["tests"] = rows
    report.state["tests_exit_code"] = code
    write_csv(
        os.path.join(report.out, "tests.csv"), ["class", "test", "result", "seconds"], rows
    )
    header = ["Class", "Test", "Result", "Seconds"]
    report.add("Tests", markdown_table(header, rows), html_table(header, rows))
    if len(rows) > 0:
        chart_test_times(rows, os.path.join(report.out, "figures", "test_times.png"))
        report.figure(
            "Test times",
            "test_times.png",
            "Each bar is one test; the red line is the rubric's 1-second limit.",
        )


# ---------------------------------------------------------------- 4 + 5 data and experiments


class EpochLog(logging.Handler):
    """Captures the train loss and validation scores the Trainer logs."""

    def __init__(self):
        super().__init__()
        self.mode = None
        self.train_loss = []
        self.val = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("--- Train epoch"):
            self.mode = "train"
            return
        if message.startswith("--- Eval epoch"):
            self.mode = "eval"
            self.val.append({})
            return
        match = re.match(r"^([a-z_]+): ([0-9.\-naninf]+)$", message)
        if match is None:
            return
        if self.mode == "train" and match.group(1) == "loss":
            self.train_loss.append(float(match.group(2)))
        if self.mode == "eval":
            self.val[-1][match.group(1)] = float(match.group(2))


def load_example(repo):
    path = os.path.join(repo, EXAMPLE)
    spec = importlib.util.spec_from_file_location("camchex_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_data_and_experiments(args, report):
    print("\n4. Data")
    import warnings

    warnings.filterwarnings("ignore")
    sys.path.insert(0, args.repo)
    import numpy
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    from pyhealth.datasets import MIMIC4CXRDataset, get_dataloader
    from pyhealth.tasks import MIMICCXRStudyClassification
    from pyhealth.tasks.mimic_cxr_study_classification import CHEXPERT_LABELS
    from pyhealth.trainer import Trainer

    example = load_example(args.repo)

    if args.data == "synthetic":
        root = example.make_synthetic_root(tempfile.mkdtemp())
    else:
        root = args.root
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = os.path.join(tempfile.gettempdir(), "camchex_cache_" + args.data)

    dataset = MIMIC4CXRDataset(
        root=root, tables=["metadata", "chexpert", "split"], cache_dir=cache_dir
    )
    all_views = dataset.set_task(
        MIMICCXRStudyClassification(image_size=args.image_size)
    )
    frontal = dataset.set_task(
        MIMICCXRStudyClassification(image_size=args.image_size, frontal_only=True)
    )
    parts = example.split_samples(all_views, args.max_train)
    frontal_test = example.split_samples(frontal)["test"]

    describe_data(parts, frontal_test, CHEXPERT_LABELS, args, report, root)

    print("\n5. Experiments")
    seeds = []
    for text in args.seeds.split(","):
        seeds.append(int(text))
    models = args.models.split(",")

    trainer_logger = logging.getLogger("pyhealth.trainer")
    trainer_logger.setLevel(logging.INFO)
    for handler in trainer_logger.handlers:
        handler.setLevel(logging.WARNING)
    trainer_logger.propagate = False

    runs = []
    per_label_rows = []
    curves = {}
    for seed in seeds:
        single_encoder = None
        for name in models:
            print(f"  training {name}, seed {seed} ...")
            torch.manual_seed(seed)
            model = example.build_model(name, all_views, args)
            if args.two_stage and name != "single_view":
                if single_encoder is None:
                    raise SystemExit("--two_stage needs single_view first in --models")
                model.frontal_encoder.load_state_dict(single_encoder)
                model.lateral_encoder.load_state_dict(single_encoder)
            n_params = 0
            for p in model.parameters():
                n_params = n_params + p.numel()
            train_loader = get_dataloader(
                parts["train"], batch_size=args.batch_size, shuffle=True, seed=seed
            )
            val_loader = get_dataloader(parts["validate"], batch_size=args.batch_size)
            test_loader = get_dataloader(parts["test"], batch_size=args.batch_size)
            frontal_loader = get_dataloader(frontal_test, batch_size=args.batch_size)
            trainer = Trainer(
                model=model, metrics=["pr_auc_macro", "roc_auc_macro"], enable_logging=False
            )
            log = EpochLog()
            trainer_logger.addHandler(log)
            start = time.time()
            trainer.train(
                train_dataloader=train_loader,
                val_dataloader=val_loader,
                epochs=args.epochs,
                optimizer_params={"lr": args.lr},
                weight_decay=1e-4,
                monitor="pr_auc_macro",
            )
            train_seconds = time.time() - start
            trainer_logger.removeHandler(log)
            if seed == seeds[0]:
                curves[name] = log
            if name == "single_view":
                single_encoder = model.encoder.state_dict()

            scores = {}
            for test_name, loader in [["all", test_loader], ["front", frontal_loader]]:
                y_true, y_prob, _ = trainer.inference(loader)
                ap_values = []
                auc_values = []
                for k in range(y_true.shape[1]):
                    positives = int(y_true[:, k].sum())
                    if positives == 0 or positives == y_true.shape[0]:
                        auc = float("nan")
                        ap = float("nan")
                    else:
                        auc = float(roc_auc_score(y_true[:, k], y_prob[:, k]))
                        ap = float(average_precision_score(y_true[:, k], y_prob[:, k]))
                        auc_values.append(auc)
                        ap_values.append(ap)
                    per_label_rows.append(
                        [seed, name, test_name, CHEXPERT_LABELS[k], positives, ap, auc]
                    )
                scores[test_name] = [
                    float(numpy.mean(ap_values)),
                    float(numpy.mean(auc_values)),
                    len(ap_values),
                ]
            runs.append(
                [
                    seed,
                    name,
                    scores["all"][0],
                    scores["all"][1],
                    scores["front"][0],
                    scores["front"][1],
                    scores["all"][2],
                    n_params,
                    train_seconds,
                ]
            )
            print(
                f"    AUROC all {scores['all'][1]:.3f}, front {scores['front'][1]:.3f},"
                f" mAP all {scores['all'][0]:.3f}, {train_seconds / 60:.1f} min"
            )

    write_csv(
        os.path.join(report.out, "results_per_seed.csv"),
        [
            "seed",
            "model",
            "map_all",
            "auroc_all",
            "map_front",
            "auroc_front",
            "labels_used",
            "parameters",
            "train_seconds",
        ],
        runs,
    )
    write_csv(
        os.path.join(report.out, "results_per_label.csv"),
        ["seed", "model", "test", "label", "positives", "ap", "auroc"],
        per_label_rows,
    )
    summarize(runs, per_label_rows, curves, models, seeds, args, report)


def describe_data(parts, frontal_test, labels, args, report, root):
    rows = []
    view_counts = {}
    images_per_study = {}
    label_counts = {}
    for name in ["train", "validate", "test"]:
        n_images = 0
        front = 0
        side = 0
        for i in range(len(parts[name])):
            sample = parts[name][i]
            views = sample["views"]
            n = 0
            for v in views.tolist():
                if v == 1:
                    front = front + 1
                    n = n + 1
                if v == 2:
                    side = side + 1
                    n = n + 1
            n_images = n_images + n
            if n not in images_per_study:
                images_per_study[n] = 0
            images_per_study[n] = images_per_study[n] + 1
            label_vector = sample["labels"].tolist()
            for k in range(len(labels)):
                if labels[k] not in label_counts:
                    label_counts[labels[k]] = {"train": 0, "validate": 0, "test": 0}
                if label_vector[k] > 0.5:
                    label_counts[labels[k]][name] = label_counts[labels[k]][name] + 1
        view_counts[name] = [front, side]
        rows.append([name, len(parts[name]), n_images, front, side])
    rows.append(["test (frontal only)", len(frontal_test), "", "", ""])
    patients = {}
    for name in ["train", "validate", "test"]:
        patients[name] = set()
        for i in range(len(parts[name])):
            patients[name].add(str(parts[name][i]["patient_id"]))
    overlap = []
    for a, b in [["train", "validate"], ["train", "test"], ["validate", "test"]]:
        shared = patients[a] & patients[b]
        if len(shared) > 0:
            overlap.append(a + "/" + b + ": " + str(len(shared)))
    report.state["patient_overlap"] = overlap
    report.check(
        "Data", "no patient appears in two splits", len(overlap) == 0, str(overlap)
    )
    for row in rows:
        print("  " + str(row))
    header = ["Split", "Studies", "Images", "Frontal", "Lateral"]
    write_csv(os.path.join(report.out, "data_splits.csv"), header, rows)
    label_rows = []
    for name in labels:
        c = label_counts[name]
        label_rows.append([name, c["train"], c["validate"], c["test"]])
    write_csv(
        os.path.join(report.out, "data_label_counts.csv"),
        ["label", "train", "validate", "test"],
        label_rows,
    )
    note = data_note(args)
    report.add(
        "Data",
        note + "\n\n" + markdown_table(header, rows),
        "<p>" + escape(note) + "</p>" + html_table(header, rows),
    )
    report.add(
        "Label counts (positive studies)",
        markdown_table(["Label", "Train", "Validate", "Test"], label_rows),
        html_table(["Label", "Train", "Validate", "Test"], label_rows),
    )
    rare = []
    for row in label_rows:
        if row[3] < 5:
            rare.append(row[0])
    report.check(
        "Data",
        "every label has at least 5 positive test studies",
        len(rare) == 0,
        str(rare),
        True,
    )
    figures = os.path.join(report.out, "figures")
    chart_label_counts(label_rows, os.path.join(figures, "label_counts.png"))
    report.figure(
        "Label counts",
        "label_counts.png",
        "Positive studies per finding in each split. Rare labels give noisy scores.",
    )
    chart_images_per_study(
        images_per_study, view_counts, os.path.join(figures, "views.png")
    )
    report.figure(
        "Images and views",
        "views.png",
        "Left: how many images each study has. Right: frontal vs lateral images per split.",
    )
    if args.data == "mimic" and not args.allow_mimic_images:
        report.add(
            "Sample studies",
            "Skipped for MIMIC: real patient images stay off slides and public videos "
            "unless you add --allow_mimic_images after checking the data use agreement.",
            "<p>Skipped for MIMIC: real patient images stay off slides and public videos "
            "unless you add --allow_mimic_images after checking the data use agreement.</p>",
        )
    else:
        made = chart_sample_studies(root, os.path.join(figures, "sample_studies.png"))
        if made:
            report.figure(
                "Sample studies",
                "sample_studies.png",
                "Three studies as the model sees them: frontal views first, then lateral.",
            )


def data_note(args):
    if args.data == "synthetic":
        return (
            "Synthetic data: random pixels and random labels. Scores are meaningless; "
            "this run only proves the whole pipeline works."
        )
    if args.data == "indiana":
        return (
            "Public substitute dataset (Indiana/Open-i, converted to MIMIC-CXR's layout). "
            "Labels and views are approximations; not comparable to the paper."
        )
    return "MIMIC-CXR-JPG subset, official split."


def summarize(runs, per_label_rows, curves, models, seeds, args, report):
    summary_rows = []
    summary = {}
    for name in models:
        values = {"map_all": [], "auc_all": [], "map_front": [], "auc_front": [], "sec": []}
        params = 0
        for run_row in runs:
            if run_row[1] != name:
                continue
            values["map_all"].append(run_row[2])
            values["auc_all"].append(run_row[3])
            values["map_front"].append(run_row[4])
            values["auc_front"].append(run_row[5])
            values["sec"].append(run_row[8])
            params = run_row[7]
        stats = {}
        for key in values:
            stats[key] = mean_and_std(values[key])
        summary[name] = stats
        n = len(seeds)
        summary_rows.append(
            [
                NICE_NAMES[name],
                fmt(stats["auc_all"][0], stats["auc_all"][1], n),
                fmt(stats["auc_front"][0], stats["auc_front"][1], n),
                fmt(stats["map_all"][0], stats["map_all"][1], n),
                fmt(stats["map_front"][0], stats["map_front"][1], n),
                f"{params / 1e6:.1f} M",
                f"{stats['sec'][0] / 60:.1f}",
            ]
        )
    header = [
        "Model",
        "AUROC all views",
        "AUROC front only",
        "mAP all views",
        "mAP front only",
        "Parameters",
        "Train min",
    ]
    report.state["summary"] = summary
    report.state["models"] = models
    write_csv(os.path.join(report.out, "results_summary.csv"), header, summary_rows)
    note = data_note(args) + f" Mean over {len(seeds)} seed(s). " + settings_text(args)
    report.add(
        "Results",
        note + "\n\n" + markdown_table(header, summary_rows),
        "<p>" + escape(note) + "</p>" + html_table(header, summary_rows),
    )

    figures = os.path.join(report.out, "figures")
    chart_results(summary, models, os.path.join(figures, "results_auroc.png"), "auc")
    report.figure(
        "AUROC by model",
        "results_auroc.png",
        "Macro AUROC on the test set with all views and with frontal views only "
        "(the missing-lateral test). Error bars: standard deviation over seeds.",
    )
    chart_results(summary, models, os.path.join(figures, "results_map.png"), "map")
    report.figure(
        "mAP by model",
        "results_map.png",
        "Macro mean average precision, same two test sets.",
    )
    chart_vs_paper(summary, models, args, os.path.join(figures, "vs_paper.png"))
    report.figure(
        "Ours vs the paper",
        "vs_paper.png",
        "The paper's numbers are on CXR-LT 2023 at full scale with clinical data; ours "
        "are image-only on a smaller subset. Compare direction, not exact values.",
    )
    chart_per_label(per_label_rows, models, seeds[0], os.path.join(figures, "per_label.png"))
    report.figure(
        "AUROC per finding",
        "per_label.png",
        "First seed, all-views test. Gaps are findings with no positive test studies.",
    )
    chart_curves(curves, os.path.join(figures, "training_curves.png"))
    report.figure(
        "Training curves",
        "training_curves.png",
        "First seed. Left: training loss per epoch. Right: validation mAP per epoch "
        "(the best epoch's weights are kept).",
    )
    write_paste_texts(summary, models, seeds, args, report)


def write_paste_texts(summary, models, seeds, args, report):
    n = len(seeds)
    lines = []
    lines.append(f"Results ({data_label(args)}, {settings_text(args)}):")
    lines.append("")
    lines.append("    model                        AUROC all   AUROC front   mAP all")
    for name in models:
        s = summary[name]
        lines.append(
            f"    {NICE_NAMES[name]:<28} {fmt(s['auc_all'][0], s['auc_all'][1], n):<11} "
            f"{fmt(s['auc_front'][0], s['auc_front'][1], n):<13} "
            f"{fmt(s['map_all'][0], s['map_all'][1], n)}"
        )
    lines.append("")
    lines.append("Setup: ConvNeXt-Tiny encoders, 14 CheXpert labels, official split.")
    lines.append('"Front" = the same test studies with lateral images removed.')
    lines.append("")
    lines.append("Findings: <2-3 sentences: which model won, whether view dropout")
    lines.append("helped with the lateral view missing, and why the numbers differ")
    lines.append("from the paper>.")
    docstring = "\n".join(lines)
    with open(os.path.join(report.out, "paste_into_example_docstring.txt"), "w") as f:
        f.write(docstring + "\n")

    best = None
    for name in models:
        if best is None or summary[name]["auc_all"][0] > summary[best]["auc_all"][0]:
            best = name
    slide = []
    slide.append(f"Data: {data_label(args)}")
    slide.append(f"Best AUROC (all views): {NICE_NAMES[best]} "
                 f"{summary[best]['auc_all'][0]:.3f}")
    if "multi_view" in summary and "multi_view_dropout" in summary:
        a = summary["multi_view"]["auc_front"][0]
        b = summary["multi_view_dropout"]["auc_front"][0]
        slide.append(f"Front-only AUROC, multi-view without vs with dropout: {a:.3f} vs {b:.3f}")
    if "single_view" in summary and "multi_view" in summary:
        a = summary["single_view"]["auc_all"][0]
        b = summary["multi_view"]["auc_all"][0]
        slide.append(f"Single vs multi-view AUROC: {a:.3f} vs {b:.3f} "
                     f"(paper: 0.837 vs 0.859 on CXR-LT 2023)")
    with open(os.path.join(report.out, "slide_numbers.txt"), "w") as f:
        f.write("\n".join(slide) + "\n")
    report.add(
        "Ready to paste",
        "Example docstring (also in paste_into_example_docstring.txt):\n\n```\n"
        + docstring
        + "\n```\n\nSlide numbers (also in slide_numbers.txt):\n\n```\n"
        + "\n".join(slide)
        + "\n```",
        "<p>Example docstring (paste_into_example_docstring.txt):</p><pre>"
        + escape(docstring)
        + "</pre><p>Slide numbers (slide_numbers.txt):</p><pre>"
        + escape("\n".join(slide))
        + "</pre>",
    )


def data_label(args):
    if args.data == "synthetic":
        return "synthetic data, scores meaningless"
    if args.data == "indiana":
        return "Indiana/Open-i substitute, not comparable to the paper"
    return "MIMIC-CXR-JPG subset"


# ---------------------------------------------------------------- 6 charts


def plt_module():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    return plt


COLORS = {
    "single_view": "#2f6fdf",
    "multi_view": "#1f9d74",
    "multi_view_dropout": "#8a4fd6",
}


def chart_test_times(rows, path):
    plt = plt_module()
    names = []
    seconds = []
    for row in rows:
        names.append(row[1].replace("test_", ""))
        seconds.append(float(row[3]))
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(rows) + 1.2))
    ax.barh(names, seconds, color="#2f6fdf")
    ax.axvline(1.0, color="#d64545", linestyle="--")
    ax.text(1.0, -0.9, " 1 s limit", color="#d64545")
    ax.set_xlabel("seconds")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_label_counts(label_rows, path):
    plt = plt_module()
    names = []
    train = []
    test = []
    for row in label_rows:
        names.append(row[0])
        train.append(row[1])
        test.append(row[3])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    positions = list(range(len(names)))
    left = []
    right = []
    for p in positions:
        left.append(p - 0.2)
        right.append(p + 0.2)
    ax.barh(left, train, height=0.4, label="train", color="#2f6fdf")
    ax.barh(right, test, height=0.4, label="test", color="#e08a2c")
    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("positive studies")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_images_per_study(images_per_study, view_counts, path):
    plt = plt_module()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    keys = sorted(images_per_study.keys())
    counts = []
    labels = []
    for k in keys:
        counts.append(images_per_study[k])
        labels.append(str(k))
    axes[0].bar(labels, counts, color="#2f6fdf")
    axes[0].set_xlabel("images in the study")
    axes[0].set_ylabel("studies")
    splits = ["train", "validate", "test"]
    front = []
    side = []
    for name in splits:
        front.append(view_counts[name][0])
        side.append(view_counts[name][1])
    axes[1].bar(splits, front, label="frontal", color="#2f6fdf")
    axes[1].bar(splits, side, bottom=front, label="lateral", color="#1f9d74")
    axes[1].set_ylabel("images")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_sample_studies(root, path):
    import gzip

    from PIL import Image

    meta_path = os.path.join(root, "mimic-cxr-2.0.0-metadata.csv.gz")
    if not os.path.exists(meta_path):
        return False
    studies = {}
    order = []
    with gzip.open(meta_path, "rt") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row["study_id"]
            if sid not in studies:
                studies[sid] = []
                order.append(sid)
            studies[sid].append(row)
    chosen = []
    for sid in order:
        positions = []
        for row in studies[sid]:
            positions.append(str(row["ViewPosition"]).upper())
        has_front = "PA" in positions or "AP" in positions
        has_side = "LATERAL" in positions or "LL" in positions
        if has_front and has_side:
            chosen.append(sid)
        if len(chosen) == 3:
            break
    if len(chosen) == 0:
        return False
    plt = plt_module()
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]
    for r in range(len(chosen)):
        rows = studies[chosen[r]]
        ordered = []
        for row in rows:
            if str(row["ViewPosition"]).upper() in ["PA", "AP"]:
                ordered.append(row)
        for row in rows:
            if str(row["ViewPosition"]).upper() in ["LATERAL", "LL"]:
                ordered.append(row)
        for c in range(3):
            ax = axes[r][c]
            ax.axis("off")
            if c >= len(ordered):
                ax.set_title("empty slot (padding)", fontsize=10, color="#888888")
                continue
            row = ordered[c]
            subject = row["subject_id"]
            image_path = os.path.join(
                root,
                "files",
                "p" + subject[:2],
                "p" + subject,
                "s" + row["study_id"],
                row["dicom_id"] + ".jpg",
            )
            if not os.path.exists(image_path):
                ax.set_title("image not on disk", fontsize=10)
                continue
            image = Image.open(image_path).convert("L")
            ax.imshow(image, cmap="gray")
            ax.set_title(f"study {r + 1}: {row['ViewPosition']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


def chart_results(summary, models, path, metric):
    plt = plt_module()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = ["all views", "front only"]
    width = 0.8 / len(models)
    for m in range(len(models)):
        name = models[m]
        s = summary[name]
        if metric == "auc":
            means = [s["auc_all"][0], s["auc_front"][0]]
            stds = [s["auc_all"][1], s["auc_front"][1]]
        else:
            means = [s["map_all"][0], s["map_front"][0]]
            stds = [s["map_all"][1], s["map_front"][1]]
        xs = []
        for g in range(len(groups)):
            xs.append(g - 0.4 + width * (m + 0.5))
        bars = ax.bar(
            xs, means, width * 0.92, yerr=stds, capsize=4,
            color=COLORS.get(name, "#777777"), label=NICE_NAMES[name],
        )
        for b in range(len(bars)):
            ax.text(
                xs[b], means[b] + stds[b] + 0.01, f"{means[b]:.3f}",
                ha="center", fontsize=9,
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(groups)
    if metric == "auc":
        ax.set_ylabel("macro AUROC")
        ax.axhline(0.5, color="#999999", linestyle=":")
        lowest = 1.0
        for name in models:
            for key in ["auc_all", "auc_front"]:
                if summary[name][key][0] < lowest:
                    lowest = summary[name][key][0]
        ax.set_ylim(min(0.4, lowest - 0.05), 1.0)
    else:
        ax.set_ylabel("macro mAP")
        ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_vs_paper(summary, models, args, path):
    plt = plt_module()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for i in range(2):
        ax = axes[i]
        names = []
        ours = []
        theirs = []
        for name in ["single_view", "multi_view"]:
            if name not in summary:
                continue
            names.append(NICE_NAMES[name])
            if i == 0:
                ours.append(summary[name]["auc_all"][0])
                theirs.append(PAPER[name][1])
            else:
                ours.append(summary[name]["map_all"][0])
                theirs.append(PAPER[name][0])
        xs = list(range(len(names)))
        left = []
        right = []
        for x in xs:
            left.append(x - 0.18)
            right.append(x + 0.18)
        ax.bar(left, theirs, 0.34, color="#bbbbbb", label="paper (CXR-LT 2023)")
        ax.bar(right, ours, 0.34, color="#2f6fdf", label="ours (" + args.data + ")")
        for x in range(len(xs)):
            ax.text(left[x], theirs[x] + 0.01, f"{theirs[x]:.3f}", ha="center", fontsize=9)
            ax.text(right[x], ours[x] + 0.01, f"{ours[x]:.3f}", ha="center", fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels(names)
        if i == 0:
            ax.set_ylabel("macro AUROC")
            ax.set_ylim(min(0.4, min(ours) - 0.05), 1.0)
        else:
            ax.set_ylabel("macro mAP")
            ax.set_ylim(0, 0.6)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    if args.data != "mimic":
        fig.suptitle("Different data: compare the direction, not the values", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_per_label(per_label_rows, models, seed, path):
    plt = plt_module()
    labels = []
    values = {}
    for name in models:
        values[name] = {}
    for row in per_label_rows:
        if row[0] != seed or row[2] != "all":
            continue
        if row[3] not in labels:
            labels.append(row[3])
        values[row[1]][row[3]] = row[6]
    fig, ax = plt.subplots(figsize=(9, 6))
    height = 0.8 / len(models)
    for m in range(len(models)):
        ys = []
        xs = []
        for i in range(len(labels)):
            ys.append(i - 0.4 + height * (m + 0.5))
            value = values[models[m]].get(labels[i], float("nan"))
            if value != value:
                value = 0.0
            xs.append(value)
        ax.barh(
            ys, xs, height * 0.92,
            color=COLORS.get(models[m], "#777777"), label=NICE_NAMES[models[m]],
        )
    ax.set_yticks(list(range(len(labels))))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0.5, color="#999999", linestyle=":")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("AUROC (dotted line = 0.5, a coin flip)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def chart_curves(curves, path):
    plt = plt_module()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in curves:
        log = curves[name]
        epochs = []
        for i in range(len(log.train_loss)):
            epochs.append(i + 1)
        axes[0].plot(
            epochs, log.train_loss, marker="o",
            color=COLORS.get(name, "#777777"), label=NICE_NAMES[name],
        )
        val_map = []
        val_epochs = []
        for i in range(len(log.val)):
            if "pr_auc_macro" in log.val[i]:
                val_map.append(log.val[i]["pr_auc_macro"])
                val_epochs.append(i + 1)
        axes[1].plot(
            val_epochs, val_map, marker="o",
            color=COLORS.get(name, "#777777"), label=NICE_NAMES[name],
        )
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation mAP")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- 6b requirements

# Manual items: tick them in manual_checklist.txt (next to the results folders)
# by changing "[ ]" to "[x]". The script reads that file on every run.
MANUAL_ITEMS = [
    ["S1", "Rubric: submission", "One PR for the group, opened against PyHealth master", 0],
    ["S2", "Rubric: submission", '"Allow edits by maintainers" is ticked on the PR', 0],
    ["S3", "Rubric: submission", "PR link submitted on Gradescope", 0],
    ["S4", "Rubric: submission", "All 3 members added to every Gradescope submission", 0],
    ["F6", "Rubric: PR format", "PR description follows the example PR format", 1],
    ["V1", "Rubric: video", "Video is 4 to 7 minutes long", 2],
    ["V2", "Rubric: video", "Explains the general problem clearly", 2],
    ["V3", "Rubric: video", "Explains the paper's specific approach clearly", 2],
    ["V4", "Rubric: video", "Shows our results, compares them with the paper's, explains why", 2],
    ["V5", "Rubric: video", "Explains our extension (view dropout) and its results", 2],
    ["V6", "Rubric: video", "Slides made; public video link submitted on Gradescope", 0],
    ["G1", "Rubric: Google Form", "Edison submitted the final-project Google Form", 15],
    ["G2", "Rubric: Google Form", "Dylan submitted his Google Form", 0],
    ["G3", "Rubric: Google Form", "Zihan submitted his Google Form", 0],
    ["P21", "Proposal", "Each member wrote/reviewed their own tests and docs", 0],
    ["P22", "Proposal", "Chats saved for the AI-use form", 0],
    ["P23", "Proposal", "If no MIMIC access: told course staff about the reduced scope", 0],
]


def read_manual(args):
    folder = os.path.dirname(args.out)
    path = os.path.join(folder, "manual_checklist.txt")
    if not os.path.exists(path):
        lines = []
        lines.append("# Tick an item by changing [ ] to [x], then rerun run_all.py.")
        for item in MANUAL_ITEMS:
            lines.append(f"[ ] {item[0]:<4} {item[2]}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
    done = set()
    with open(path) as f:
        for line in f:
            match = re.match(r"^\s*\[[xX]\]\s+(\S+)", line)
            if match is not None:
                done.add(match.group(1))
    return path, done


def test_names(report):
    names = []
    passed = set()
    for row in report.state.get("tests", []):
        names.append(row[0] + "." + row[1])
        if row[2] == "PASS":
            passed.add(row[0] + "." + row[1])
    return names, passed


def any_passed(passed, words):
    found = []
    for name in passed:
        for word in words:
            if word in name and name not in found:
                found.append(name)
    return found


def check_named(report, text):
    for row in report.checks:
        if text in row[1]:
            return row[2]
    return "WARN"


def class_bases(source, class_name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            bases = []
            for base in node.bases:
                bases.append(ast.unparse(base))
            return bases
    return []


def class_doc(source, class_name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            doc = ast.get_docstring(node)
            if doc is None:
                return ""
            return doc
    return ""


def forward_keys(repo):
    sys.path.insert(0, os.path.join(repo, "tests", "core"))
    import shutil

    import test_camchex

    folder, dataset, batch = test_camchex.make_fixture()
    try:
        from pyhealth.models import CaMCheXSingleView

        single = CaMCheXSingleView(dataset)
        multi = test_camchex.quick_multi_view(
            dataset, embed_dim=32, num_heads=2, num_layers=1
        )
        keys = []
        for model in [single, multi]:
            out = model(**batch)
            keys.append(sorted(out.keys()))
            out["loss"].backward()
        return keys
    finally:
        shutil.rmtree(folder)


def check_pr_text(args, report):
    folder = os.path.dirname(args.out)
    path = os.path.join(folder, "PR_DESCRIPTION.md")
    if not os.path.exists(path):
        return path, None
    with open(path, encoding="utf-8") as f:
        return path, f.read()


def stage_requirements(args, report):
    print("\n6. Requirements: rubric + proposal")
    repo = args.repo
    model_src = read(repo, "pyhealth/models/camchex.py")
    task_src = read(repo, "pyhealth/tasks/mimic_cxr_study_classification.py")
    example_src = read(repo, EXAMPLE)
    docs_src = read(repo, "docs/api/models/pyhealth.models.CaMCheX.rst")
    names, passed = test_names(report)
    manual_path, manual_done = read_manual(args)
    pr_path, pr_text = check_pr_text(args, report)
    summary = report.state.get("summary")
    rows = []

    def add(req_id, source, text, points, status, evidence):
        rows.append([req_id, source, text, points, status, evidence])
        print(f"  {status:<5} {req_id:<4} {text}")

    def yes(condition):
        if condition:
            return "PASS"
        return "FAIL"

    # ---- rubric 1: core implementation (model + task), 20 pts
    src = "Rubric: core"
    bases = class_bases(model_src, "CaMCheXSingleView") + class_bases(
        model_src, "CaMCheXMultiView"
    )
    add("C1", src, "Models inherit from BaseModel", 2,
        yes(bases.count("BaseModel") == 2), str(bases))
    try:
        keys = forward_keys(repo)
        needed = ["logit", "loss", "y_prob", "y_true"]
        ok = True
        for k in keys:
            for n in needed:
                if n not in k:
                    ok = False
        add("C2", src, "forward() returns loss, y_prob, y_true, logit (both models, run live)",
            5, yes(ok), str(keys[0]))
    except Exception as error:
        add("C2", src, "forward() returns loss, y_prob, y_true, logit", 5, "FAIL", repr(error))
    found = any_passed(passed, ["forward_outputs", "padding_does_not_change"])
    add("C3", src, "Clear forward pass, verified by forward/padding tests", 3,
        yes(len(found) >= 3), ", ".join(found))
    found = any_passed(passed, ["bad_arguments", "bad_backbone", "empty_batch", "mismatched"])
    add("C4", src, "Initialization validates its configuration", 2,
        yes(len(found) >= 3), ", ".join(found))
    add("C5", src, "Task inherits from BaseTask", 2,
        yes("BaseTask" in class_bases(task_src, "MIMICCXRStudyClassification")), "")
    ok = "task_name" in task_src and "input_schema" in task_src
    ok = ok and "output_schema" in task_src and "def __call__" in task_src
    add("C6", src, "Task defines task_name, input_schema, output_schema, __call__", 5,
        yes(ok), "")
    found = any_passed(passed, ["uncertain", "frontal_first", "times_all_zero", "unknown_view"])
    add("C7", src, "Feature extraction and label generation tested", 3,
        yes(len(found) >= 4), ", ".join(found))
    add("C8", src, "Follows PyHealth task pattern (one sample dict per study)", 2,
        yes(len(any_passed(passed, ["one_sample_per_labeled_study"])) > 0), "")

    # ---- rubric 1: documentation + code quality (counted for each contribution)
    src = "Rubric: docs/quality"
    add("D1", src, "Google-style docstrings everywhere", 2,
        worst([check_named(report, "camchex.py has docstrings"),
               check_named(report, "classification.py has docstrings"),
               check_named(report, "camchex.py uses Google style"),
               check_named(report, "classification.py uses Google style")]), "")
    add("D2", src, "Type hints for all methods", 2,
        worst([check_named(report, "camchex.py has type hints"),
               check_named(report, "classification.py has type hints")]), "")
    ok = "Examples:" in class_doc(model_src, "CaMCheXSingleView")
    ok = ok and "Examples:" in class_doc(model_src, "CaMCheXMultiView")
    ok = ok and "Examples:" in class_doc(task_src, "MIMICCXRStudyClassification")
    add("D3", src, "High-level description and usage examples", 1, yes(ok), "")
    add("D4", src, "PEP8, 88-character lines", 1,
        worst([check_named(report, "black --check"),
               check_named(report, "no line over 88")]), "")
    add("D5", src, "snake_case / PascalCase naming", 1,
        check_named(report, "snake_case functions"), "")
    add("D6", src, "Well-structured, readable code", 1,
        worst([check_named(report, "camchex.py has docstrings"),
               check_named(report, "black --check")]),
        "proxy: documented + black-formatted; a person still judges this")

    # ---- rubric 2: required file updates, 12 pts
    src = "Rubric: files"
    add("F1", src, "Core implementation files", 3,
        worst([check_named(report, "pyhealth/models/camchex.py"),
               check_named(report, "pyhealth/tasks/mimic_cxr_study_classification.py")]), "")
    add("F2", src, "Documentation .rst files (model and task)", 3,
        worst([check_named(report, "pyhealth.models.CaMCheX.rst"),
               check_named(report, "MIMICCXRStudyClassification.rst")]), "")
    add("F3", src, "Index .rst files updated", 2,
        worst([check_named(report, "models.rst lists"),
               check_named(report, "tasks.rst lists")]), "")
    add("F4", src, "examples/{dataset}_{task_name}_{model}.py", 1,
        check_named(report, "name is examples/"), EXAMPLE)
    add("F5", src, "Test files for model and task", 3,
        worst([check_named(report, "tests/core/test_camchex.py"),
               check_named(report, "tests/core/test_mimic_cxr_study_classification.py")]),
        "")

    # ---- rubric 3: tests, 11 pts
    src = "Rubric: tests"
    add("T1", src, "Synthetic data only (no real or demo datasets)", 2,
        worst([check_named(report, "test_camchex.py uses synthetic"),
               check_named(report, "classification.py uses synthetic")]), "")
    add("T2", src, "Fast: every test under 1 s, whole suite in seconds", 2,
        worst([check_named(report, "every test under 1 s"),
               check_named(report, "all tests pass")]), "")
    add("T3", src, "Temporary folders and cleanup", 1,
        worst([check_named(report, "test_camchex.py writes files only"),
               check_named(report, "builds data in memory")]), "")
    groups = [
        ["instantiation", ["bad_arguments", "bad_backbone", "encoder_shape"]],
        ["forward pass", ["forward_outputs"]],
        ["output shapes", ["forward_outputs", "encoder_shape", "pad_study_images"]],
        ["gradients", ["gradients"]],
    ]
    missing = []
    for group in groups:
        if len(any_passed(passed, group[1])) == 0:
            missing.append(group[0])
    add("T4", src, "Model coverage: instantiation, forward, shapes, gradients", 3,
        yes(len(missing) == 0), "missing: " + str(missing))
    groups = [
        ["sample processing", ["one_sample", "split_and_schema"]],
        ["label generation", ["uncertain"]],
        ["feature extraction", ["frontal_first", "times_all_zero", "frontal_only"]],
        ["edge cases", ["bad_max_images", "unknown_view", "without_split", "max_images_cap"]],
    ]
    missing = []
    for group in groups:
        if len(any_passed(passed, group[1])) == 0:
            missing.append(group[0])
    add("T5", src, "Task coverage: samples, labels, features, edge cases", 3,
        yes(len(missing) == 0), "missing: " + str(missing))

    # ---- rubric 4: ablation / example, 5 pts
    src = "Rubric: ablation"
    ok = "--backbone" in example_src and "--image_size" in example_src
    ok = ok and "multi_view_dropout" in example_src and "MIMIC4CXRDataset" in example_src
    add("A1", src, "Varies configurations on an existing PyHealth dataset", 2, yes(ok),
        "models x backbone x image size, on MIMIC4CXRDataset")
    if summary is None:
        add("A2", src, "Performance compared across configurations", 2, "WARN",
            "not run (--quick); run without --quick")
    else:
        add("A2", src, "Performance compared across configurations", 2,
            yes(len(summary) >= 3), str(len(summary)) + " models scored")
    doc = ast.get_docstring(ast.parse(example_src))
    if doc is None:
        doc = ""
    status = "PASS"
    if "Results" not in doc or "0.___" in doc:
        status = "WARN"
    add("A3", src, "Setup and findings documented in the example docstring", 1, status,
        "paste paste_into_example_docstring.txt, add the findings sentences")
    add("A4", src, "Runnable with synthetic data", 0,
        yes(summary is not None or "--synthetic" in example_src), "")
    add("A5", src, "Comments explain the ablation", 0, yes("Ablation" in doc), "")
    ok = "view_dropout" in model_src and len(any_passed(passed, ["view_dropout_keeps_one_image"])) > 0
    add("A6", src, "Extension is novel (not in the paper) and implemented", 5, yes(ok),
        "view dropout, tested")

    # ---- rubric 5: PR description, 7 pts (checks PR_DESCRIPTION.md)
    src = "Rubric: PR format"
    if pr_text is None:
        for item in [["F1", "Names and NetIDs", 1.5], ["F2", "Type of contribution", 1],
                     ["F3", "Link to the paper", 1], ["F4", "High-level description", 1.5],
                     ["F5", "File guide", 1]]:
            add("P" + item[0], src, item[1], item[2], "TODO",
                "save your final PR text as " + pr_path)
    else:
        netids = 0
        for netid in ["dgrivas2", "evsiu2", "zihanl13"]:
            if netid in pr_text:
                netids = netids + 1
        add("PF1", src, "Names and NetIDs of all 3 members", 1.5, yes(netids == 3),
            str(netids) + " of 3 NetIDs")
        add("PF2", src, "Type of contribution", 1,
            yes("Task" in pr_text and "Model" in pr_text), "")
        add("PF3", src, "Link to the original paper", 1, yes(PAPER_LINK in pr_text), "")
        add("PF4", src, "High-level description", 1.5,
            yes("CaMCheXSingleView" in pr_text and "CaMCheXMultiView" in pr_text), "")
        files = 0
        for path in REQUIRED_FILES:
            if path in pr_text:
                files = files + 1
        add("PF5", src, "File guide listing the files to review", 1,
            yes(files >= 9), str(files) + " of 11 files named")
        add("PF6", src, "No template blanks left", 0, yes("<" not in pr_text), "")

    # ---- submission rules
    src = "Rubric: submission"
    code, _ = run(["git", "merge-base", "--is-ancestor", "upstream/master", "HEAD"], repo)
    if code == 0:
        add("S0", src, "Branch is rebased on upstream master", 0, "PASS", "")
    else:
        add("S0", src, "Branch is rebased on upstream master", 0, "WARN",
            "do this last: git fetch upstream, git rebase upstream/master")
    add("S5", src, "Only our 11 files in the PR, no data", 0,
        check_named(report, "no extra files in the PR"), "")
    add("S6", src, "PR relates to the paper (paper linked in the example)", 0,
        yes(PAPER_LINK in example_src), "")

    # ---- proposal commitments
    src = "Proposal"
    from pyhealth.tasks.mimic_cxr_study_classification import CHEXPERT_LABELS

    add("P1", src, "Image-only, 14 CheXpert labels", 0,
        yes(len(CHEXPERT_LABELS) == 14), str(len(CHEXPERT_LABELS)) + " labels")
    add("P2", src, "Images grouped by patient and study", 0,
        yes(len(any_passed(passed, ["one_sample_per_labeled_study"])) > 0), "")
    add("P3", src, "Official split kept", 0, yes(len(any_passed(passed, ["split_and_schema"])) > 0), "")
    ok = "uncertain" in task_src and "Blank" in task_src
    add("P4", src, "Uncertain and missing label handling documented", 0, yes(ok), "")
    add("P5", src, "Restricted data never in the public repo", 0,
        check_named(report, "no extra files in the PR"), "")
    add("P6", src, "ImageNet-pretrained weights available (--pretrained)", 0,
        yes("pretrained" in model_src), "")
    if args.data != "synthetic" and not args.pretrained and not args.quick:
        add("P6b", src, "This real-data run used --pretrained", 0, "WARN",
            "the proposal says we start from ImageNet weights")
    add("P7", src, "BaseModel taking images + view types, returns probabilities + loss",
        0, yes("view_key" in model_src), "")
    add("P8", src, "Reuses PyHealth's existing MIMIC-CXR loader", 0,
        yes("MIMIC4CXRDataset" in example_src), "")
    add("P9", src, "Handles studies with different image counts", 0,
        yes(len(any_passed(passed, ["test_pad_study_images"])) > 0), "")
    add("P10", src, "Synthetic tests for outputs and gradients", 0,
        yes(len(any_passed(passed, ["gradients"])) >= 2), "")
    add("P11", src, "Documentation and a runnable training/evaluation example", 0,
        worst([check_named(report, "pyhealth.models.CaMCheX.rst"),
               check_named(report, "name is examples/")]), "")
    add("P12", src, "Credits the authors' code", 0,
        yes("phillipSloan/CaMCheX" in example_src), "")
    add("P13", src, "Model choice uses validation data only", 0,
        yes("val_dataloader=val_loader" in example_src and 'monitor="pr_auc_macro"' in example_src),
        "")
    overlap = report.state.get("patient_overlap")
    if overlap is None:
        add("P14", src, "Patients separate across splits", 0, "WARN", "not run (--quick)")
    else:
        add("P14", src, "Patients separate across splits", 0, yes(len(overlap) == 0),
            str(overlap))
    add("P15", src, "View dropout keeps at least one image", 0,
        yes(len(any_passed(passed, ["test_view_dropout_keeps_one_image"])) > 0), "")
    if summary is None:
        add("P16", src, "Single vs multi-view compared (study-level mAP and AUROC)", 0,
            "WARN", "not run (--quick)")
        add("P17", src, "All-views vs front-only tested; dropout effect on the drop", 0,
            "WARN", "not run (--quick)")
    else:
        hypothesis = hypothesis_text(summary)
        add("P16", src, "Single vs multi-view compared (study-level mAP and AUROC)", 0,
            yes("single_view" in summary and "multi_view" in summary), hypothesis)
        add("P17", src, "All-views vs front-only tested; dropout effect on the drop", 0,
            yes("multi_view_dropout" in summary), dropout_text(summary))
    if args.data == "mimic" and summary is not None:
        add("P18", src, "Evaluated on real MIMIC-CXR data", 0, "PASS", "")
    else:
        add("P18", src, "Evaluated on real MIMIC-CXR data", 0, "WARN",
            "synthetic/Indiana runs do not replace it (proposal); see P23")

    # ---- manual items from manual_checklist.txt
    for item in MANUAL_ITEMS:
        if item[0] in manual_done:
            add(item[0], item[1], item[2], item[3], "DONE",
                "ticked in manual_checklist.txt")
        else:
            add(item[0], item[1], item[2], item[3], "TODO",
                "tick it in " + manual_path)

    report.requirements = rows
    write_csv(
        os.path.join(report.out, "requirements.csv"),
        ["id", "source", "requirement", "points", "status", "evidence"],
        rows,
    )
    write_pr_draft(args, report, pr_path)


def worst(statuses):
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def hypothesis_text(summary):
    single = summary["single_view"]["auc_all"][0]
    multi = summary["multi_view"]["auc_all"][0]
    if multi > single:
        return f"multi-view beat single-view ({multi:.3f} vs {single:.3f} AUROC): supports"
    return f"single-view beat multi-view ({single:.3f} vs {multi:.3f} AUROC): does not support"


def dropout_text(summary):
    if "multi_view" not in summary or "multi_view_dropout" not in summary:
        return ""
    drop = summary["multi_view"]["auc_all"][0] - summary["multi_view"]["auc_front"][0]
    drop_d = summary["multi_view_dropout"]["auc_all"][0]
    drop_d = drop_d - summary["multi_view_dropout"]["auc_front"][0]
    if drop_d < drop:
        verdict = "smaller drop with dropout"
    else:
        verdict = "no smaller drop with dropout"
    return f"AUROC drop all->front: {drop:+.3f} without, {drop_d:+.3f} with ({verdict})"


def write_pr_draft(args, report, pr_path):
    summary = report.state.get("summary")
    lines = []
    lines.append("## Contributors")
    lines.append("- Dylan Rivas (dgrivas2)")
    lines.append("- Edison Siu (evsiu2)")
    lines.append("- Zihan Li (zihanl13)")
    lines.append("")
    lines.append("## Type of contribution")
    lines.append("Task + Model (CS 598 DL4H reproduction, Option 4: subset of the full "
                 "pipeline)")
    lines.append("")
    lines.append("## Original paper")
    lines.append('Sloan, Simpson & Mirmehdi, "Clinically-aligned Multi-modal Chest X-ray '
                 'Classification" (CaMCheX), ML4H 2025, PMLR 297:228-242.')
    lines.append("https://proceedings.mlr.press/v297/sloan26a.html")
    lines.append("Authors' code: https://github.com/phillipSloan/CaMCheX")
    lines.append("")
    lines.append("## What this PR adds")
    lines.append("- `MIMICCXRStudyClassification`: groups a study's images (frontal first), "
                 "records each image's view, and predicts the 14 CheXpert findings.")
    lines.append("- `CaMCheXSingleView`: one ConvNeXt encoder scores each image; the study "
                 "score is the masked mean of image probabilities.")
    lines.append("- `CaMCheXMultiView`: separate frontal and lateral ConvNeXt encoders, "
                 "tokens with position and view embeddings, fused by a Transformer "
                 "through a [CLS] token.")
    lines.append("- Extension (not in the paper): `view_dropout` hides random images "
                 "during training while keeping one, for robustness to missing views.")
    lines.append("")
    lines.append("## Ablation / example")
    lines.append("`examples/mimic4_cxr_study_classification_camchex.py` trains all three "
                 "models and reports macro mAP and AUROC on all views and frontal-only "
                 "test studies. `--synthetic` runs it without data.")
    if summary is not None:
        lines.append("")
        lines.append("Results (" + data_label(args) + "):")
        lines.append("")
        lines.append("| Model | AUROC all | AUROC front | mAP all |")
        lines.append("| --- | --- | --- | --- |")
        for name in report.state["models"]:
            s = summary[name]
            lines.append(f"| {NICE_NAMES[name]} | {s['auc_all'][0]:.3f} | "
                         f"{s['auc_front'][0]:.3f} | {s['map_all'][0]:.3f} |")
    lines.append("")
    lines.append("## File guide")
    lines.append("| File | What to review |")
    lines.append("| --- | --- |")
    guide = [
        ["pyhealth/tasks/mimic_cxr_study_classification.py", "The study-level task"],
        ["pyhealth/models/camchex.py", "Padding helper, encoder, both models"],
        ["pyhealth/tasks/__init__.py", "Export"],
        ["pyhealth/models/__init__.py", "Export"],
        ["docs/api/tasks/pyhealth.tasks.MIMICCXRStudyClassification.rst", "Task docs"],
        ["docs/api/models/pyhealth.models.CaMCheX.rst", "Model docs"],
        ["docs/api/tasks.rst", "Index entry"],
        ["docs/api/models.rst", "Index entry"],
        ["tests/core/test_mimic_cxr_study_classification.py", "11 task tests"],
        ["tests/core/test_camchex.py", "17 model tests"],
        ["examples/mimic4_cxr_study_classification_camchex.py", "Ablation script"],
    ]
    for row in guide:
        lines.append("| `" + row[0] + "` | " + row[1] + " |")
    lines.append("")
    lines.append("## Tests")
    lines.append("`pytest tests/core/test_camchex.py "
                 "tests/core/test_mimic_cxr_study_classification.py`: 27 tests, synthetic "
                 "data only, each under 1 s.")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(report.out, "PR_DESCRIPTION_draft.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if not os.path.exists(pr_path):
        with open(pr_path, "w", encoding="utf-8") as f:
            f.write(text)
        print("  wrote a starting PR description to", pr_path, "(edit it, then rerun)")


# ---------------------------------------------------------------- 7 write the report


def write_report(report, args, started):
    counts = report.counts()
    for row in report.requirements:
        if row[4] == "FAIL":
            counts["FAIL"] = counts["FAIL"] + 1
    minutes = (time.time() - started) / 60
    if counts["FAIL"] == 0:
        verdict = "All required checks pass."
    else:
        verdict = f"{counts['FAIL']} required check(s) FAIL. Fix them before submitting."
    header = ["Area", "Check", "Result", "Detail"]
    write_csv(os.path.join(report.out, "checks.csv"), header, report.checks)

    md = []
    md.append("# CaMCheX project report")
    md.append("")
    md.append(f"**{verdict}** {counts['PASS']} pass, {counts['WARN']} warn, "
              f"{counts['FAIL']} fail. Run took {minutes:.1f} min.")
    md.append("")
    req_header = ["ID", "Source", "Requirement", "Points", "Status", "Evidence"]
    totals = {}
    for row in report.requirements:
        totals[row[4]] = totals.get(row[4], 0) + 1
    req_line = ""
    for key in ["PASS", "DONE", "WARN", "TODO", "FAIL"]:
        if key in totals:
            req_line = req_line + f"{totals[key]} {key}  "
    md.append("## Requirements checklist (rubric + proposal)")
    md.append("")
    md.append(req_line + "  (manual items: tick them in manual_checklist.txt)")
    md.append("")
    md.append(markdown_table(req_header, report.requirements))
    md.append("")
    md.append("## Checks")
    md.append("")
    md.append(markdown_table(header, report.checks))
    for section in report.sections:
        md.append("")
        md.append("## " + section[0])
        md.append("")
        md.append(section[1])
    with open(os.path.join(report.out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    css = (
        "body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1000px;"
        "margin:32px auto;padding:0 20px;color:#1d2330;line-height:1.5}"
        "h1{margin-bottom:4px}h2{margin-top:36px;border-bottom:1px solid #e3e6ec;"
        "padding-bottom:6px}table{border-collapse:collapse;width:100%;font-size:14px;"
        "margin:10px 0}td,th{border:1px solid #e3e6ec;padding:6px 8px;text-align:left;overflow-wrap:anywhere}"
        "th{background:#f4f6f9}img{max-width:100%;border:1px solid #e3e6ec;"
        "border-radius:8px}figure{margin:12px 0 24px}figcaption{color:#5b6475;"
        "font-size:14px}pre{background:#f4f6f9;padding:12px;border-radius:8px;"
        "overflow-x:auto}.pass{color:#1a7f37;font-weight:600}.fail{color:#c62828;"
        "font-weight:700}.warn{color:#b26a00;font-weight:600}.verdict{font-size:18px;"
        "padding:12px 16px;border-radius:8px;background:#eef6ee}"
        ".verdict.bad{background:#fdecec}.todo{color:#3559b7;font-weight:600}"
    )
    verdict_class = "verdict"
    if counts["FAIL"] > 0:
        verdict_class = "verdict bad"
    h = []
    h.append("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    h.append("<title>CaMCheX project report</title><style>" + css + "</style></head><body>")
    h.append("<h1>CaMCheX project report</h1>")
    h.append(f"<p class='{verdict_class}'><b>{escape(verdict)}</b> {counts['PASS']} pass, "
             f"{counts['WARN']} warn, {counts['FAIL']} fail. Run took {minutes:.1f} min.</p>")
    h.append("<h2>Requirements checklist (rubric + proposal)</h2>")
    h.append("<p>" + escape(req_line) + " Manual items: change [ ] to [x] in "
             "manual_checklist.txt, then rerun.</p>")
    h.append(html_table(req_header, report.requirements))
    h.append("<h2>Checks</h2>")
    h.append(html_table(header, report.checks))
    for section in report.sections:
        h.append("<h2>" + escape(section[0]) + "</h2>")
        h.append(section[2])
    h.append("</body></html>")
    with open(os.path.join(report.out, "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    return verdict, counts


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", required=True, help="your PyHealth folder")
    parser.add_argument("--data", default="synthetic", choices=["synthetic", "indiana", "mimic"])
    parser.add_argument("--root", default=None, help="data folder (indiana or mimic)")
    parser.add_argument("--out", default=None, help="results folder (default: next to repo)")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--quick", action="store_true", help="checks and tests only")
    parser.add_argument("--models", default="single_view,multi_view,multi_view_dropout")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_train", type=int, default=None)
    parser.add_argument("--backbone", default="convnext_tiny")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--two_stage", action="store_true")
    parser.add_argument("--allow_mimic_images", action="store_true")
    args = parser.parse_args()

    args.repo = os.path.abspath(args.repo)
    if not os.path.exists(os.path.join(args.repo, "pyhealth")):
        raise SystemExit("--repo must be your PyHealth folder")
    if args.data != "synthetic" and args.root is None:
        raise SystemExit("--root is required with --data " + args.data)
    if args.two_stage and not args.models.startswith("single_view"):
        raise SystemExit("--two_stage needs single_view first in --models")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise SystemExit("matplotlib is missing: run  pip install matplotlib")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    if args.out is None:
        parent = os.path.dirname(args.repo)
        args.out = os.path.join(parent, "camchex_results", stamp + "_" + args.data)
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    print("Results folder:", args.out)

    started = time.time()
    report = Report(args.out)
    stages = [stage_environment, stage_checks, stage_tests]
    if not args.quick:
        stages.append(stage_data_and_experiments)
    stages.append(stage_requirements)
    for stage in stages:
        try:
            stage(args, report)
        except SystemExit:
            raise
        except Exception as error:
            report.check(stage.__name__, "stage finished", False, repr(error))
            print("  stage failed:", repr(error))

    verdict, counts = write_report(report, args, started)
    print("\n" + verdict)
    print(f"{counts['PASS']} pass, {counts['WARN']} warn, {counts['FAIL']} fail")
    print("Open:", os.path.join(args.out, "report.html"))


if __name__ == "__main__":
    main()
