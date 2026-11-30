"""Verify, submit, and track IEEE-CIS predictions with the official Kaggle CLI."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from itertools import zip_longest
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4


PROJECT = Path(__file__).resolve().parent
COMPETITION = "ieee-fraud-detection"
HISTORY = PROJECT / ".kaggle_history"
COLUMNS = ["TransactionID", "isFraud"]


def default_data_dir(project=PROJECT):
    repo_data = project.parent / "data"
    course_data = project.parents[1] / "Kaggle_Data" / COMPETITION
    return repo_data if (repo_data / "train_transaction.csv").is_file() else course_data


def file_sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify(predictions, sample):
    with predictions.open(newline="", encoding="utf-8-sig") as prediction_file, \
            sample.open(newline="", encoding="utf-8-sig") as sample_file:
        predicted = csv.reader(prediction_file)
        expected = csv.reader(sample_file)
        if next(predicted, None) != COLUMNS or next(expected, None) != COLUMNS:
            raise ValueError("Expected exactly the TransactionID,isFraud header in both files.")
        ids = set()
        for line, (row, reference) in enumerate(zip_longest(predicted, expected), start=2):
            if row is None or reference is None:
                raise ValueError("Prediction and sample row counts differ.")
            if len(row) != 2 or len(reference) != 2 or not row[0].isascii() or not row[0].isdecimal():
                raise ValueError(f"Invalid CSV row at line {line}.")
            if row[0] != reference[0] or row[0] in ids:
                raise ValueError(f"Transaction IDs must follow sample order without duplicates (line {line}).")
            try:
                probability = float(row[1])
            except ValueError:
                raise ValueError(f"Invalid probability at line {line}.") from None
            if not 0 <= probability <= 1:
                raise ValueError(f"Probability must be finite and between 0 and 1 (line {line}).")
            ids.add(row[0])
    if not ids:
        raise ValueError("The submission must contain predictions.")
    return len(ids)


def cli(*arguments):
    executable = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    if not executable.is_file():
        raise RuntimeError("Install the official Kaggle CLI in the Python environment running this script.")
    return subprocess.run(
        [str(executable), "competitions", *arguments],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )


def save_record(path, record):
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def submit(args, parser):
    if not args.approve:
        parser.error("Review the verified CSV, then add --approve when you intend to upload it.")
    rows = verify(args.file, args.sample)
    digest = file_sha256(args.file)
    report = json.loads(args.model_report.read_text(encoding="utf-8"))
    if (report.get("mode") != "kaggle" or report.get("submission_rows") != rows
            or report.get("submission_sha256") != digest):
        raise ValueError("The model report must match the exact CSV produced by the Kaggle refit.")

    run_id = uuid4().hex
    description = f"EEE405 Random Forest {run_id}"
    HISTORY.mkdir(exist_ok=True)
    path = HISTORY / f"{run_id}.json"
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "competition": COMPETITION,
        "description": description,
        "file": args.file.name,
        "sha256": digest,
        "model_report": report,
        "status": "upload_started",
    }
    save_record(path, record)
    result = cli("submit", "-c", COMPETITION, "-f", str(args.file.resolve()), "-m", description)
    reference = re.search(r"Submission ref:\s*(\d+)", result.stdout, re.IGNORECASE)
    if reference:
        record["kaggle_ref"] = reference[1]
    record["status"] = "accepted" if result.returncode == 0 else "upload_result_unknown"
    save_record(path, record)
    if result.returncode:
        raise RuntimeError("Kaggle did not confirm the upload. Check scores or My Submissions before retrying.")
    print(f"Upload accepted. Run scores to refresh the ROC-AUC. Local record: {path.name}")


def scores():
    result = cli("submissions", "-c", COMPETITION, "-v")
    if result.returncode:
        raise RuntimeError("Kaggle could not list submissions. Check CLI authentication and competition access.")
    if "No submissions found" in result.stdout or not result.stdout.strip():
        print("No Kaggle submissions found.")
        return
    reader = csv.DictReader(result.stdout.lstrip("\ufeff").splitlines())
    required = {"ref", "description", "status", "publicScore", "privateScore"}
    if not required.issubset(reader.fieldnames or []):
        raise RuntimeError("Unexpected Kaggle CLI output. Check the installed CLI version.")
    entries = list(reader)
    by_description = {entry["description"]: entry for entry in entries}
    for path in sorted(HISTORY.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        entry = by_description.get(record["description"])
        if entry:
            record.update(kaggle_ref=entry["ref"], status=entry["status"],
                          public_roc_auc=entry["publicScore"] or None,
                          private_roc_auc=entry["privateScore"] or None)
            save_record(path, record)
    print("Kaggle ref | Status | Public ROC-AUC | Private ROC-AUC")
    for entry in entries:
        print(" | ".join(entry[key] or "—" for key in ("ref", "status", "publicScore", "privateScore")))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "submit"):
        command = commands.add_parser(name)
        command.add_argument("--file", type=Path, default=PROJECT / "submission_random_forest.csv")
        command.add_argument("--sample", type=Path, default=default_data_dir() / "sample_submission.csv")
        if name == "submit":
            command.add_argument("--model-report", type=Path, default=PROJECT / "final_kaggle_refit.json")
            command.add_argument("--approve", action="store_true")
    commands.add_parser("scores")
    args = parser.parse_args()

    try:
        if args.command == "verify":
            print(f"Verified {verify(args.file, args.sample):,} predictions in sample order.")
        elif args.command == "submit":
            submit(args, parser)
        else:
            scores()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
