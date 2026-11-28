"""Prepare REST-meta-MDD ROI derivatives for RECO after provider-authorized access.

Run ``python prepare_mdd.py --show-download-info`` for the official access steps.
No participant data, passwords, or phenotypes are included in this repository.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


ACCESS_URL = "https://rfmri.org/REST-meta-MDD"
DATA_URL = "https://doi.org/10.57760/sciencedb.o00115.00013"
DUA_URL = "https://rfmri.org/sites/default/files/REST-meta-MDD_Data_Use_Agreement.pdf"
ROI_ORDER_URL = "https://rfmri.org/RfMRIMapsDataSharingStructure"
SITE4_URL = "https://rfmri.org/content/rest-meta-mdd-excluded-subjects"
ATLAS_RANGES = {"aal116": (0, 116), "cc200": (228, 428)}
SUPPORTED_SIGNAL_COUNTS = (1833, 2233)
SUBJECT_PATTERN = re.compile(r"^S([1-9][0-9]*)-[A-Za-z0-9][A-Za-z0-9_.-]*$")


def show_download_info() -> None:
    """Print access instructions without importing scientific dependencies."""
    print(f"""REST-meta-MDD official access instructions
1. Read the provider's current instructions: {ACCESS_URL}
2. Download the REST-meta-MDD archives from Science Data Bank: {DATA_URL}
   If the provider gives you a direct HTTPS archive link, this optional command
   downloads it without storing the link in the generated dataset metadata:
   python prepare_mdd.py --download-url-env MDD_ARCHIVE_URL --archive-path data/raw/mdd/archive.zip
   Set MDD_ARCHIVE_URL locally to that provider-issued link before running.
3. Read and sign the Data Use Agreement: {DUA_URL}
   Email your scanned signed copy yourself to rfmrilab@gmail.com to obtain
   the unzip password and phenotypic information. This script does not send email,
   submit agreements, supply credentials, or bypass the provider's access rules.
4. Extract the authorized archive locally. For GSR inputs, locate
   Results/ROISignals_FunImgARglobalCWF (the exact archive layout may vary).
5. Supply the provider's phenotype workbook with MDD / Controls sheets and an ID
   column, or a CSV with subject_id,label,site_name (MDD=1, control=0).
   Workbook filenames are not fixed. Unsupported layouts must be converted to
   that CSV explicitly using the provider's documented diagnosis coding.
6. Run:
   python prepare_mdd.py --signal-dir /path/to/ROISignals_FunImgARglobalCWF --phenotype /path/to/phenotypes.xlsx

ROI column order: {ROI_ORDER_URL}
Site S4 is excluded by default following the provider's correction: {SITE4_URL}
Keep downloaded data, phenotypes, passwords, and generated datasets out of Git.
""")


def archive_kind(path: Path) -> str | None:
    """Recognize common archive signatures; reject HTML/login landing pages.

    This is a format check, not an integrity or decryption check. The provider's
    extraction tool must still validate the complete archive after downloading.
    """
    with path.open("rb") as handle:
        header = handle.read(512)
    signatures = {
        "ZIP": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        "7z": (b"7z\xbc\xaf\x27\x1c",),
        "RAR": (b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01\x00"),
        "gzip": (b"\x1f\x8b",),
        "bzip2": (b"BZh",),
        "XZ": (b"\xfd7zXZ\x00",),
    }
    for kind, prefixes in signatures.items():
        if header.startswith(prefixes):
            return kind
    if header[257:262] == b"ustar":
        return "tar"
    return None


def download_archive(url: str, destination: Path) -> Path:
    """Fetch only an explicit provider-issued HTTPS archive link.

    The caller supplies a direct link after completing the provider's access
    process. No Science Data Bank API, token, password, or agreement submission
    is embedded here. URLs are deliberately omitted from messages and metadata.
    """
    from reco.preprocessing import download_file

    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("The provider-issued download URL must be a complete HTTPS URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Do not embed account usernames or passwords in the download URL.")
    if destination.exists() and not destination.is_file():
        raise ValueError(f"Archive destination is not a file: {destination}")
    cached = destination.is_file() and destination.stat().st_size > 0
    try:
        downloaded = download_file(url, destination)
    except (OSError, ValueError) as error:
        # A signed download URL can contain credentials. Do not echo exception
        # text from a remote server or the supplied URL into shareable logs.
        code = getattr(error, "code", None)
        status = f" (HTTP {code})" if isinstance(code, int) else ""
        raise ValueError(
            f"Archive download failed{status}; check connectivity and obtain a current "
            "direct HTTPS archive link from the provider. The URL was not printed.") from None
    kind = archive_kind(downloaded)
    if kind is None:
        raise ValueError(
            f"The file at {downloaded} is not a recognized ZIP, 7z, RAR, gzip, bzip2, "
            "XZ, or tar archive. A DOI landing page or HTML login page is not a direct "
            "archive download. The file was kept for inspection; remove it yourself or "
            "choose a new --archive-path before retrying with the correct link.")
    action = "reused existing" if cached else "downloaded"
    print(f"[archive] {action} {kind} file: {downloaded}")
    print("The archive signature is valid; full integrity and decryption are checked during extraction.")
    print("Extract it yourself using the password supplied by the provider. Then run prepare_mdd.py "
          "with --signal-dir and --phenotype. No password or participant data is included here.")
    return downloaded


def clean_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def record_from_values(subject: object, label: object, site: object,
                       source: str) -> dict:
    subject_id = clean_text(subject)
    match = SUBJECT_PATTERN.fullmatch(subject_id)
    if match is None:
        raise ValueError(f"{source}: invalid subject_id {subject_id!r}; expected S<number>-<subject>.")
    site_name = f"S{int(match.group(1))}"
    supplied_site = clean_text(site)
    if supplied_site and supplied_site != site_name:
        raise ValueError(f"{source}: site_name {supplied_site!r} disagrees with {subject_id!r}.")
    label_text = clean_text(label)
    if label_text not in {"0", "1", "0.0", "1.0"}:
        raise ValueError(f"{source}: label must be 0 (control) or 1 (MDD), got {label!r}.")
    return {"subject_id": subject_id, "label": int(float(label_text)),
            "site_name": site_name}


def read_phenotype(path: Path, header_row: int = 1) -> list[dict]:
    """Read a known two-sheet workbook or an explicitly normalized CSV.

    The provider distributes phenotypes after the agreement is signed; their
    current workbook schema is not assumed to be publicly accessible or fixed.
    Unknown sheet/column structures therefore fail instead of guessing labels.
    """
    records = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for _ in range(header_row - 1):
                next(handle, None)
            reader = csv.DictReader(handle)
            fields = [clean_text(item) for item in (reader.fieldnames or [])]
            if len(fields) != len(set(fields)):
                raise ValueError("Phenotype CSV has duplicate column names.")
            if not {"subject_id", "label", "site_name"}.issubset(fields):
                raise ValueError("Phenotype CSV requires subject_id,label,site_name columns.")
            reader.fieldnames = fields
            for number, row in enumerate(reader, header_row + 1):
                if not any(clean_text(value) for value in row.values()):
                    continue
                if None in row:
                    raise ValueError(f"CSV row {number}: too many fields.")
                if not clean_text(row.get("site_name")):
                    raise ValueError(f"CSV row {number}: site_name is required.")
                records.append(record_from_values(
                    row["subject_id"], row["label"], row["site_name"], f"CSV row {number}"))
    elif path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet_names = {name.strip().lower(): name for name in workbook.sheetnames}
            if not {"mdd", "controls"}.issubset(sheet_names):
                raise ValueError(
                    "Unsupported workbook: expected MDD and Controls sheets. Convert the "
                    "provider's phenotype to CSV subject_id,label,site_name using its codebook.")
            for sheet, label in (("mdd", 1), ("controls", 0)):
                title = sheet_names[sheet]
                rows = workbook[title].iter_rows(min_row=header_row, values_only=True)
                fields = [clean_text(item).lower() for item in next(rows, ())]
                nonempty = [item for item in fields if item]
                if len(nonempty) != len(set(nonempty)):
                    raise ValueError(f"{title}: duplicate column names.")
                id_field = "subject_id" if "subject_id" in fields else "id"
                if id_field not in fields:
                    raise ValueError(f"{title}: expected ID or subject_id column at row {header_row}.")
                id_index = fields.index(id_field)
                site_index = fields.index("site_name") if "site_name" in fields else None
                for number, values in enumerate(rows, header_row + 1):
                    if not any(clean_text(value) for value in values):
                        continue
                    subject = values[id_index] if id_index < len(values) else None
                    site = values[site_index] if site_index is not None and site_index < len(values) else None
                    records.append(record_from_values(subject, label, site, f"{title} row {number}"))
        finally:
            workbook.close()
    else:
        raise ValueError("--phenotype must be an .xlsx workbook or normalized .csv file.")
    if not records:
        raise ValueError("Phenotype has no subject records.")
    counts = Counter(record["subject_id"] for record in records)
    duplicates = sorted(subject for subject, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate phenotype IDs are not allowed: {duplicates[:10]}")
    return sorted(records, key=lambda row: (int(row["site_name"][1:]), row["subject_id"]))


def prepare(args: argparse.Namespace) -> dict[str, Path]:
    import numpy as np
    from scipy.io import loadmat
    from reco.preprocessing import connectivity, write_dataset, write_json

    if not args.signal_dir.is_dir():
        raise ValueError(f"Signal directory does not exist: {args.signal_dir}")
    variants = {"ROISignals_FunImgARglobalCWF": "gsr", "ROISignals_FunImgARCWF": "nogsr"}
    if args.signal_dir.name not in variants:
        raise ValueError(
            "Point --signal-dir directly at ROISignals_FunImgARglobalCWF (GSR) "
            "or ROISignals_FunImgARCWF (no GSR), not the archive root. "
            "Preserve the provider's directory name to record preprocessing provenance.")
    variant = variants[args.signal_dir.name]
    records = read_phenotype(args.phenotype, args.phenotype_header_row)
    excluded_sites = [] if args.include_site4 else ["S4"]
    retained = [row for row in records if row["site_name"] not in excluded_sites]
    if not retained:
        raise ValueError("No subjects remain after excluding site S4.")
    paths = {}
    for path in sorted(args.signal_dir.glob("ROISignals_*.mat")):
        subject_id = path.stem.removeprefix("ROISignals_")
        if subject_id in paths:
            raise ValueError(f"Duplicate MAT subject ID: {subject_id}")
        paths[subject_id] = path
    if not paths:
        raise ValueError("No ROISignals_*.mat files found in --signal-dir.")
    missing = [row["subject_id"] for row in retained if row["subject_id"] not in paths]
    if missing and not args.allow_missing:
        raise ValueError(
            f"Missing MAT files for {len(missing)} phenotype subjects (first: {missing[:10]}). "
            "Check extraction and selected directory; use --allow-missing only for an intentional subset.")
    atlases = list(ATLAS_RANGES) if args.atlas == "both" else [args.atlas]
    matrices = {atlas: [] for atlas in atlases}
    included = {atlas: [] for atlas in atlases}
    roi_counts = {atlas: Counter() for atlas in atlases}
    audit = []
    for index, record in enumerate(records, 1):
        subject_id = record["subject_id"]
        entry = {"subject_id": subject_id, "site_name": record["site_name"], "atlases": {}}
        if record["site_name"] in excluded_sites:
            entry["excluded_reason"] = "site_S4_provider_correction"
            audit.append(entry)
            continue
        if subject_id not in paths:
            entry["excluded_reason"] = "missing_mat_allowed_explicitly"
            audit.append(entry)
            continue
        try:
            data = loadmat(paths[subject_id], variable_names=["ROISignals"])
        except (OSError, ValueError, TypeError, NotImplementedError) as error:
            raise ValueError(f"Cannot read {paths[subject_id].name}: {error}") from error
        if "ROISignals" not in data:
            raise ValueError(f"{paths[subject_id].name}: missing ROISignals field.")
        signal = np.asarray(data["ROISignals"])
        if signal.ndim != 2 or signal.shape[0] < 3 or signal.shape[1] not in SUPPORTED_SIGNAL_COUNTS:
            raise ValueError(
                f"{paths[subject_id].name}: expected ROISignals shape (timepoints>=3, 1833 or 2233), "
                f"got {signal.shape}. Do not transpose or reinterpret unknown atlas layouts.")
        if not np.issubdtype(signal.dtype, np.number) or np.iscomplexobj(signal):
            raise ValueError(f"{paths[subject_id].name}: ROISignals must be real numeric values.")
        signal = signal.astype(np.float64, copy=False)
        entry["timepoints"] = int(signal.shape[0])
        entry["source_roi_count"] = int(signal.shape[1])
        for atlas in atlases:
            start, stop = ATLAS_RANGES[atlas]
            raw = signal[:, start:stop]
            finite_columns = np.isfinite(raw).all(axis=0)
            nonfinite = np.flatnonzero(~finite_columns)
            finite_indices = np.flatnonzero(finite_columns)
            finite_raw = raw[:, finite_columns]
            with np.errstate(over="ignore", invalid="ignore"):
                centered = finite_raw - finite_raw.mean(axis=0, keepdims=True)
                norms = np.linalg.norm(centered, axis=0)
                spans = np.ptp(finite_raw, axis=0)
            threshold = np.finfo(np.float64).eps
            constant = finite_indices[(norms <= threshold) | (spans <= threshold)]
            unstable = finite_indices[~np.isfinite(norms) | ~np.isfinite(spans)]
            invalid = np.union1d(np.union1d(nonfinite, constant), unstable)
            details = {"included": not bool(invalid.size),
                       "nonfinite_roi_indices_zero_based": nonfinite.tolist(),
                       "constant_roi_indices_zero_based": constant.tolist(),
                       "unstable_roi_indices_zero_based": unstable.tolist()}
            if invalid.size:
                details["excluded_reason"] = "nonfinite_constant_or_numerically_unstable_roi"
            else:
                matrices[atlas].append(connectivity(raw, expected_rois=stop - start))
                included[atlas].append(record)
                roi_counts[atlas][str(signal.shape[1])] += 1
            entry["atlases"][atlas] = details
        audit.append(entry)
        if index % 100 == 0:
            print(f"[MDD] checked {index}/{len(records)} subjects", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / f"mdd_{variant}_audit.json"
    write_json(audit_path, {"subjects": audit, "missing_subject_count": len(missing),
                            "orphan_mat_count": len(set(paths) - {r["subject_id"] for r in records})})
    empty = [atlas for atlas in atlases if not included[atlas]]
    if empty:
        raise ValueError(f"No valid subjects for {empty}; inspect {audit_path}.")
    single_class = [atlas for atlas in atlases
                    if {row["label"] for row in included[atlas]} != {0, 1}]
    if single_class:
        raise ValueError(f"Both diagnostic classes are required for {single_class}; inspect {audit_path}.")
    output = {}
    for atlas in atlases:
        selected = included[atlas]
        start, stop = ATLAS_RANGES[atlas]
        metadata = {
            "dataset": "REST-meta-MDD", "atlas": atlas,
            "global_signal_regression": variant == "gsr",
            "source_signal_directory_name": args.signal_dir.name,
            "source_phenotype_filename": args.phenotype.name,
            "atlas_columns_zero_based_half_open": [start, stop],
            "supported_source_roi_counts": list(SUPPORTED_SIGNAL_COUNTS),
            "included_source_roi_counts": dict(roi_counts[atlas]),
            "roi_order_source": ROI_ORDER_URL, "access_source": ACCESS_URL,
            "excluded_sites": excluded_sites, "site4_correction_source": SITE4_URL,
            "selection": "Exclude S4 by default; require finite, nonconstant values in every selected ROI.",
            "atlas_cohort_policy": "Each atlas is filtered independently; atlas cohorts can differ.",
            "missing_mat_allowed": bool(args.allow_missing),
            "label_mapping": {"0": "control", "1": "MDD"},
            "phenotype_subject_count": len(records), "included_subject_count": len(selected),
            "subject_order": "numeric site number, then lexicographic subject ID",
            "class_counts": dict(Counter(str(row["label"]) for row in selected)),
            "site_counts": dict(Counter(row["site_name"] for row in selected)),
            "connectivity": "Pearson correlation of full available ROI time series; no Fisher z-transform",
            "audit_file": audit_path.name,
        }
        output[atlas] = write_dataset(
            args.output_dir / f"mdd_{variant}_{atlas}.npy", matrices[atlas],
            [row["label"] for row in selected], [row["subject_id"] for row in selected],
            [row["site_name"] for row in selected], metadata)
        print(f"[saved] {output[atlas]} ({len(selected)} subjects)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-download-info", action="store_true", help="Print official access steps and exit.")
    download_group = parser.add_mutually_exclusive_group()
    download_group.add_argument("--download-url", help="Provider-issued direct HTTPS archive link; download only.")
    download_group.add_argument("--download-url-env", help="Environment variable containing that direct link.")
    parser.add_argument("--archive-path", type=Path, help="Local archive output path for download-only mode.")
    parser.add_argument("--signal-dir", type=Path, help="An extracted ROISignals_FunImgARglobalCWF directory.")
    parser.add_argument("--phenotype", type=Path, help="Provider workbook or normalized subject_id,label,site_name CSV.")
    parser.add_argument("--phenotype-header-row", type=int, default=1, help="1-based header row (default: 1).")
    parser.add_argument("--atlas", choices=[*ATLAS_RANGES, "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--allow-missing", action="store_true", help="Explicitly allow an incomplete local MAT subset.")
    parser.add_argument("--include-site4", action="store_true", help="Override the provider-recommended S4 exclusion.")
    args = parser.parse_args()
    if args.show_download_info:
        show_download_info()
        return
    if args.download_url is not None or args.download_url_env is not None:
        if args.archive_path is None:
            parser.error("--archive-path is required with a download URL.")
        if args.signal_dir is not None or args.phenotype is not None:
            parser.error("Download-only mode cannot be combined with --signal-dir or --phenotype.")
        url = args.download_url
        if args.download_url_env is not None:
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.download_url_env) is None:
                parser.error("--download-url-env must be an environment variable name.")
            url = os.environ.get(args.download_url_env, "").strip()
            if not url:
                parser.error(f"Environment variable {args.download_url_env} is not set or empty.")
        try:
            download_archive(url, args.archive_path)
        except (OSError, ValueError, ImportError) as error:
            parser.exit(1, f"Download failed: {error}\n")
        return
    if args.archive_path is not None:
        parser.error("--archive-path requires --download-url or --download-url-env.")
    if args.signal_dir is None or args.phenotype is None:
        parser.error("--signal-dir and --phenotype are required; use --show-download-info for access steps.")
    if args.phenotype_header_row < 1:
        parser.error("--phenotype-header-row must be at least 1.")
    try:
        prepare(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
