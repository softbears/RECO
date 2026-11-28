"""Download ABIDE-I PCP ROI signals and prepare Pearson connectomes for RECO.

Only public ROI time series and the phenotype CSV are downloaded. No NIfTI
volumes or Nilearn installation are needed. See the README for cohort choices.
Official source: https://preprocessed-connectomes-project.org/abide/download.html
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sys
from urllib.error import HTTPError

import numpy as np

from reco.preprocessing import connectivity, download_file, write_dataset, write_json


SOURCE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PHENOTYPE = "Phenotypic_V1_0b_preprocessed1.csv"
ATLASES = {"aal116": ("rois_aal", 116), "cc200": ("rois_cc200", 200)}
# These are the explicit rules used by Nilearn's quality_checked=True option.
QC_RULES = {
    "qc_rater_1": {"OK"},
    "qc_anat_rater_2": {"OK", "maybe"},
    "qc_func_rater_2": {"OK", "maybe"},
    "qc_anat_rater_3": {"OK"},
    "qc_func_rater_3": {"OK"},
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--atlas", choices=[*ATLASES, "both"], default="both")
    parser.add_argument("--pipeline", choices=["cpac", "ccs", "dparsf", "niak"], default="cpac")
    parser.add_argument(
        "--strategy", default="filt_noglobal",
        choices=["filt_noglobal", "filt_global", "nofilt_noglobal", "nofilt_global"],
        help="PCP preprocessing; filt_noglobal = band-pass filtering without global-signal regression",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--download-dir", type=Path, default=Path("data/raw/abide"))
    parser.add_argument("--qc", choices=["none", "nilearn"], default="none",
                        help="none selects all records with a FILE_ID; nilearn applies the five documented rater rules")
    parser.add_argument("--max-mean-fd", type=float,
                        help="optionally require func_mean_fd strictly below this threshold, in mm")
    parser.add_argument("--subject-list", type=Path,
                        help="UTF-8 text: one FILE_ID or numeric SUB_ID per line; list order is preserved")
    parser.add_argument("--limit", type=int,
                        help="take up to N subjects, balanced by diagnosis unless --subject-list is given; for checks, not paper experiments")
    parser.add_argument("--allow-missing", action="store_true",
                        help="explicitly exclude subjects whose ROI download returns HTTP 404; other network failures remain fatal")
    parser.add_argument("--allow-invalid", action="store_true",
                        help="explicitly exclude subjects with invalid signals, including non-finite or constant ROI columns")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    parser.add_argument("--retries", type=int, default=3, help="number of download attempts")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2 for a binary dataset")
    if not np.isfinite(args.timeout) or args.timeout <= 0 or args.retries < 1:
        parser.error("--timeout and --retries must be positive")
    if args.max_mean_fd is not None and (not np.isfinite(args.max_mean_fd) or args.max_mean_fd <= 0):
        parser.error("--max-mean-fd must be finite and positive")
    return args


def read_phenotype(path, qc):
    """Validate cached CSV too; an HTML/XML error page cannot become a cohort."""
    required = {"FILE_ID", "SUB_ID", "SITE_ID", "DX_GROUP", "func_mean_fd"}
    if qc == "nilearn":
        required.update(QC_RULES)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Invalid phenotype CSV {path}: missing columns {sorted(missing)}")
        rows = [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    if not rows:
        raise ValueError(f"Empty phenotype CSV: {path}")
    return rows


def select_subjects(rows, args):
    """Keep deterministic CSV order unless a reproducible subject list is given."""
    available, excluded, seen = [], [], set()
    for row in rows:
        file_id = row["FILE_ID"]
        if not file_id or file_id == "no_filename":
            excluded.append({"subject_id": row["SUB_ID"], "reason": "no_preprocessed_filename"})
            continue
        if not re.fullmatch(r"[A-Za-z0-9_]+", file_id):
            raise ValueError(f"Unexpected FILE_ID in phenotype: {file_id!r}")
        if file_id in seen:
            raise ValueError(f"Duplicate FILE_ID in phenotype: {file_id}")
        seen.add(file_id)
        if row["DX_GROUP"] not in {"1", "2"} or not row["SITE_ID"] or not row["SUB_ID"].isdigit():
            raise ValueError(f"Invalid label, site or subject ID for {file_id}")
        reason = None
        if args.qc == "nilearn" and not all(row[k] in allowed for k, allowed in QC_RULES.items()):
            reason = "rater_qc"
        if args.max_mean_fd is not None:
            try:
                fd = float(row["func_mean_fd"])
            except ValueError:
                fd = np.nan
            if not np.isfinite(fd) or fd < 0 or fd >= args.max_mean_fd:
                reason = "mean_fd"
        if reason:
            excluded.append({"subject_id": file_id, "reason": reason})
        else:
            available.append(row)

    if args.subject_list:
        lookup = {}
        for row in available:
            lookup[row["FILE_ID"]] = row
            lookup[str(int(row["SUB_ID"]))] = row
        selected, requested = [], set()
        for line_number, line in enumerate(args.subject_list.read_text(encoding="utf-8-sig").splitlines(), 1):
            token = line.split("#", 1)[0].strip()
            if not token or token.lower() in {"file_id", "sub_id", "subject_id"}:
                continue
            key = str(int(token)) if token.isdigit() else token
            if key not in lookup:
                raise ValueError(f"Subject list line {line_number}: {token!r} is unknown, unavailable or excluded by QC")
            row = lookup[key]
            if row["FILE_ID"] in requested:
                raise ValueError(f"Duplicate subject in subject list: {row['FILE_ID']}")
            requested.add(row["FILE_ID"])
            selected.append(row)
        if not selected:
            raise ValueError("The subject list contains no subjects")
    else:
        selected = available
    if args.limit is not None:
        if args.subject_list:
            selected = selected[:args.limit]
        else:
            # Small checks should contain both diagnoses even when the CSV is
            # sorted by site/diagnosis. Keep original order after selection.
            group_one = [row for row in selected if row["DX_GROUP"] == "1"]
            group_two = [row for row in selected if row["DX_GROUP"] == "2"]
            first_count = min(len(group_one), (args.limit + 1) // 2)
            second_count = min(len(group_two), args.limit - first_count)
            first_count = min(len(group_one), args.limit - second_count)
            chosen = {row["FILE_ID"] for row in group_one[:first_count] + group_two[:second_count]}
            selected = [row for row in selected if row["FILE_ID"] in chosen]
    if not selected:
        raise ValueError("No subjects remain after selection")
    if {row["DX_GROUP"] for row in selected} != {"1", "2"}:
        raise ValueError("The selected cohort must contain ASD and control subjects; increase --limit or include both diagnoses in --subject-list")
    return selected, excluded, len(available)


def is_missing(error):
    """Only 404 means a missing derivative, never timeout, 403 or HTTP 5xx."""
    visited = set()
    while error is not None and id(error) not in visited:
        visited.add(id(error))
        if isinstance(error, HTTPError) and error.code == 404:
            return True
        error = error.__cause__ or error.__context__
    return False


def prepare(args):
    atlases = list(ATLASES) if args.atlas == "both" else [args.atlas]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "abide_preparation.json"
    audit = {
        "dataset": "ABIDE-I PCP",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "in_progress",
        "phenotype_url": f"{SOURCE}/{PHENOTYPE}",
        "roi_url_template": f"{SOURCE}/Outputs/{{pipeline}}/{{strategy}}/{{derivative}}/{{FILE_ID}}_{{derivative}}.1D",
        "pipeline": args.pipeline,
        "strategy": args.strategy,
        "atlases": atlases,
        "qc": args.qc,
        "qc_rules": {k: sorted(v) for k, v in QC_RULES.items()} if args.qc == "nilearn" else {},
        "max_mean_fd": args.max_mean_fd,
        "limit": args.limit,
        "limit_selection": "subject-list prefix" if args.subject_list else "deterministic diagnosis-balanced subset, retaining CSV order",
        "subject_list": str(args.subject_list) if args.subject_list else None,
        "allow_missing": args.allow_missing,
        "allow_invalid": args.allow_invalid,
        "label_mapping": {"0": "control (DX_GROUP=2)", "1": "ASD (DX_GROUP=1)"},
        "connectivity": "Pearson on all downloaded time points; no resampling, padding or Fisher z transform",
        "cohort_note": "All requested atlases use the same retained subjects. This is not a verified paper-specific subject manifest.",
        "excluded_signals": [],
    }
    try:
        phenotype_path = download_file(audit["phenotype_url"], args.download_dir / PHENOTYPE,
                                       timeout=args.timeout, retries=args.retries)
        audit["phenotype_sha256"] = hashlib.sha256(phenotype_path.read_bytes()).hexdigest()
        rows = read_phenotype(phenotype_path, args.qc)
        selected, excluded, available = select_subjects(rows, args)
        audit.update(phenotype_rows=len(rows), after_qc=available, excluded_metadata=excluded,
                     requested_subjects=[row["FILE_ID"] for row in selected],
                     requested_count=len(selected), processed_count=0, retained_count=0)
        if args.subject_list:
            audit["subject_list_sha256"] = hashlib.sha256(args.subject_list.read_bytes()).hexdigest()
        matrices = {atlas: [] for atlas in atlases}
        retained, labels, sites = [], [], []
        print(f"Selected {len(selected)} subjects; QC={args.qc}; pipeline={args.pipeline}/{args.strategy}", flush=True)
        for index, row in enumerate(selected, 1):
            file_id = row["FILE_ID"]
            subject_matrices = {}
            excluded_subject = False
            for atlas in atlases:
                derivative, roi_count = ATLASES[atlas]
                filename = f"{file_id}_{derivative}.1D"
                relative = Path(args.pipeline) / args.strategy / derivative / filename
                url = f"{SOURCE}/Outputs/{relative.as_posix()}"
                try:
                    local = download_file(url, args.download_dir / relative,
                                          timeout=args.timeout, retries=args.retries)
                except Exception as error:
                    if args.allow_missing and is_missing(error):
                        audit["excluded_signals"].append({"subject_id": file_id, "atlas": atlas, "reason": "HTTP 404", "url": url})
                        excluded_subject = True
                        break
                    raise RuntimeError(f"Download failed for {file_id}/{atlas}: {url}; {error}") from error
                try:
                    signal = np.loadtxt(local, dtype=np.float64, ndmin=2)
                    subject_matrices[atlas] = connectivity(signal, roi_count)
                except (OSError, ValueError) as error:
                    item = {"subject_id": file_id, "atlas": atlas, "reason": str(error), "cache_file": str(local)}
                    audit["excluded_signals"].append(item)
                    if args.allow_invalid:
                        excluded_subject = True
                        break
                    raise ValueError(f"Invalid signal {local}: {error}. Inspect the cached file; remove it to redownload if corrupt. Use --allow-invalid only to intentionally exclude this subject.") from error
            if not excluded_subject:
                for atlas in atlases:
                    matrices[atlas].append(subject_matrices[atlas])
                retained.append(file_id)
                labels.append(int(row["DX_GROUP"] == "1"))
                sites.append(row["SITE_ID"])
            audit.update(processed_count=index, retained_count=len(retained))
            if index == 1 or index % 25 == 0 or index == len(selected):
                print(f"Processed {index}/{len(selected)}; retained {len(retained)}", flush=True)
        if not retained:
            raise ValueError("No valid subjects remain; no training dataset was written")
        audit.update(retained_subjects=retained, retained_count=len(retained),
                     class_counts=dict(Counter(str(label) for label in labels)), site_counts=dict(Counter(sites)))
        audit["outputs"] = {}
        for atlas in atlases:
            metadata = {key: audit[key] for key in (
                "dataset", "created_utc", "phenotype_url", "phenotype_sha256", "pipeline", "strategy",
                "qc", "qc_rules", "max_mean_fd", "label_mapping", "connectivity", "cohort_note",
            )}
            metadata.update(atlas=atlas, source_derivative=ATLASES[atlas][0], audit_file=audit_path.name)
            output = write_dataset(args.output_dir / f"abide_{atlas}.npy", matrices[atlas],
                                   labels, retained, sites, metadata)
            audit["outputs"][atlas] = str(output)
            print(f"Saved {output}: {len(retained)} subjects x {ATLASES[atlas][1]} ROIs", flush=True)
        # A plain FILE_ID list is accepted unchanged by --subject-list on reruns.
        subject_file = args.output_dir / "abide_subjects.txt"
        subject_file.write_text("\n".join(retained) + "\n", encoding="utf-8")
        audit["retained_subject_list"] = str(subject_file)
        audit["status"] = "complete"
        write_json(audit_path, audit)
        print(f"Audit: {audit_path}; excluded signals: {len(audit['excluded_signals'])}", flush=True)
        return 0
    except Exception as error:
        audit.update(status="failed", error=str(error))
        write_json(audit_path, audit)
        print(f"ABIDE preparation failed: {error}\nAudit: {audit_path}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(prepare(parse_args()))
