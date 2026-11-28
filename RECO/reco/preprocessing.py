"""Shared download and ROI-to-connectome utilities for the public data scripts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np


def download_file(url, destination, timeout=60, retries=3):
    """Cache an HTTPS download, publishing the file only after a complete transfer.

    Existing nonempty files are reused; callers validate their content. Partial
    transfers are never treated as complete cached files. Permanent HTTP errors
    keep their original status so callers can distinguish 404 from other errors.
    """
    destination = Path(destination)
    if urlsplit(url).scheme != 'https':
        raise ValueError('Download URLs must use HTTPS.')
    if timeout <= 0 or retries < 1:
        raise ValueError('timeout must be positive and retries must be at least 1.')
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        temporary = None
        try:
            request = Request(url, headers={'User-Agent': 'RECO-data/1.0'})
            with urlopen(request, timeout=timeout) as response:
                if urlsplit(response.geturl()).scheme != 'https':
                    raise ValueError('The server redirected the download away from HTTPS.')
                expected = response.headers.get('Content-Length')
                expected = int(expected) if expected is not None else None
                received = 0
                with tempfile.NamedTemporaryFile(
                        mode='wb', dir=destination.parent,
                        prefix=destination.name + '.', suffix='.part', delete=False) as stream:
                    temporary = Path(stream.name)
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        stream.write(chunk)
                        received += len(chunk)
                if not received or (expected is not None and received != expected):
                    raise OSError(f'Incomplete download: received {received}, expected {expected} bytes.')
                os.replace(temporary, destination)
                return destination
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt + 1 == retries:
                raise
        except (URLError, TimeoutError, OSError):
            if attempt + 1 == retries:
                raise
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        time.sleep(min(2 ** attempt, 8))
    raise RuntimeError('Download did not complete.')


def connectivity(signal, expected_rois):
    """Pearson FC from unresampled [time, ROI] values, with diagonal one."""
    if np.iscomplexobj(signal):
        raise ValueError('ROI values must be real numbers.')
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] != expected_rois or signal.shape[0] < 3:
        raise ValueError(f'Expected [T>=3, {expected_rois}] ROI values; got {signal.shape}.')
    if not np.isfinite(signal).all():
        raise ValueError('ROI values contain NaN or infinity.')
    if np.any(np.ptp(signal, axis=0) <= np.finfo(np.float64).eps):
        raise ValueError('At least one ROI is constant or empty.')
    with np.errstate(over='ignore', invalid='ignore'):
        centered = signal - signal.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(centered, axis=0)
    if not np.isfinite(norm).all() or np.any(norm <= np.finfo(np.float64).eps):
        raise ValueError('At least one ROI is constant or empty.')
    normalized = centered / norm
    corr = np.clip(normalized.T @ normalized, -1., 1.)
    corr = .5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.)
    if not np.isfinite(corr).all():
        raise ValueError('Pearson FC is not finite.')
    return corr.astype(np.float32)


def write_json(path, payload):
    """Write audit metadata atomically as UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                        dir=path.parent, prefix=path.name + '.',
                                        suffix='.part', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_dataset(output, matrices, labels, subjects, sites, metadata):
    """Save exactly the FC/label/site interface consumed by the training code."""
    output = Path(output)
    if output.suffix.lower() != '.npy':
        raise ValueError('Dataset output must end in .npy.')
    if len(matrices) == 0:
        raise ValueError('No valid subjects remain; no dataset was written.')
    counts = {len(matrices), len(labels), len(subjects), len(sites)}
    if len(counts) != 1:
        raise ValueError('Matrices, labels, subjects and sites must have equal lengths.')
    raw_labels = np.asarray(labels)
    if raw_labels.ndim != 1 or not np.isin(raw_labels, [0, 1]).all():
        raise ValueError('Labels must be a one-dimensional array of 0/1 values.')
    labels = raw_labels.astype(np.int64)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError('Both diagnostic classes are required; increase the subject limit.')
    subjects = [str(value).strip() for value in subjects]
    sites = [str(value).strip() for value in sites]
    if any(not value for value in subjects + sites) or len(set(subjects)) != len(subjects):
        raise ValueError('Subject IDs must be unique and subject/site names must not be empty.')
    corr = np.stack(matrices).astype(np.float32)
    if corr.ndim != 3 or corr.shape[1] != corr.shape[2]:
        raise ValueError('Every connectome must have the same square shape.')
    if not np.isfinite(corr).all() or not np.allclose(corr, corr.transpose(0, 2, 1), atol=1e-5):
        raise ValueError('Connectomes must be finite and symmetric.')
    site_to_id = {name: index for index, name in enumerate(sorted(set(sites)))}
    payload = {
        'corr': corr,
        'label': labels,
        'site': np.asarray([site_to_id[name] for name in sites], dtype=np.int64),
        'site_name': np.asarray(sites),
        'subject_id': np.asarray(subjects),
        'site_to_id': site_to_id,
        'provenance': metadata,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=output.parent,
                                        prefix=output.name + '.', suffix='.part',
                                        delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, payload, allow_pickle=True)
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return output
