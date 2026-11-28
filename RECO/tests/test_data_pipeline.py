"""Offline checks for shared utilities and ABIDE-I; no MDD test data is generated."""
from __future__ import annotations

import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

import prepare_abide
from reco import preprocessing
from reco.data import load_connectome, validate_model_atlas


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='reco_test_')
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(Path(tempfile.gettempdir()).resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.rng = np.random.default_rng(42)

    def test_pearson_matches_numpy(self):
        signal = self.rng.normal(size=(31, 116))
        actual = preprocessing.connectivity(signal, 116)
        np.testing.assert_allclose(actual, np.corrcoef(signal.T), atol=1e-7)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual.diagonal(), np.ones(116))

    def test_bad_roi_values_are_rejected(self):
        for value in (0., 1000.123, np.nan, np.inf):
            signal = self.rng.normal(size=(196, 116))
            signal[:, 3] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                preprocessing.connectivity(signal, 116)
        with self.assertRaises(ValueError):
            preprocessing.connectivity(np.ones((5, 116), complex) * (1 + 1j), 116)
        with self.assertRaises(ValueError):
            preprocessing.connectivity(np.ones((2, 116)), 116)

    def test_dataset_roundtrip_and_duplicate_rejection(self):
        matrices = [preprocessing.connectivity(self.rng.normal(size=(20, 116)), 116)
                    for _ in range(4)]
        path = preprocessing.write_dataset(self.root / 'prepared.npy', matrices,
            [0, 1, 0, 1], ['fake-a', 'fake-b', 'fake-c', 'fake-d'],
            ['S1', 'S1', 'S2', 'S2'], {'synthetic_test': True})
        ts, fc, labels, sites = load_connectome(path)
        self.assertEqual(tuple(fc.shape), (4, 116, 116))
        self.assertEqual(tuple(ts.shape), (4, 116, 1))
        np.testing.assert_array_equal(labels, [0, 1, 0, 1])
        np.testing.assert_array_equal(sites, [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            preprocessing.write_dataset(self.root / 'bad.npy', matrices, [0, 1, 0, 1],
                                        ['same'] * 4, ['S1'] * 4, {})
        with self.assertRaises(ValueError):
            validate_model_atlas('rplgn', 116)
        with self.assertRaises(ValueError):
            validate_model_atlas('graphtf', 200, 'aal116')

    def test_download_is_atomic_and_reuses_cache(self):
        class Response(io.BytesIO):
            def __init__(self, content, length):
                super().__init__(content)
                self.headers = {'Content-Length': str(length)}

            def geturl(self):
                return 'https://example.test/file'

        path = self.root / 'file'
        with patch.object(preprocessing, 'urlopen', return_value=Response(b'ab', 3)):
            with self.assertRaises(OSError):
                preprocessing.download_file('https://example.test/file', path, retries=1)
        self.assertFalse(path.exists())
        self.assertFalse(list(self.root.glob('*.part')))
        with patch.object(preprocessing, 'urlopen', return_value=Response(b'abc', 3)) as fetch:
            preprocessing.download_file('https://example.test/file', path)
            preprocessing.download_file('https://example.test/file', path)
            self.assertEqual(fetch.call_count, 1)
        self.assertEqual(path.read_bytes(), b'abc')

    def test_404_and_permissions_are_distinct(self):
        for status, missing in ((404, True), (403, False), (500, False)):
            error = HTTPError('https://example.test/file', status, 'test', {}, None)
            self.assertEqual(prepare_abide.is_missing(error), missing)
            with patch.object(preprocessing, 'urlopen', side_effect=error):
                with self.assertRaises(HTTPError) as captured:
                    preprocessing.download_file('https://example.test/file', self.root / 'bad', retries=1)
            self.assertEqual(captured.exception.code, status)

    def test_abide_label_mapping_and_two_atlas_alignment(self):
        phenotype = self.root / 'phenotype.csv'
        fields = ['FILE_ID', 'SUB_ID', 'SITE_ID', 'DX_GROUP', 'func_mean_fd']
        with phenotype.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([
                dict(zip(fields, ['SYNTH_1', '1', 'SYNTH', '1', '.1'])),
                dict(zip(fields, ['SYNTH_2', '2', 'SYNTH', '2', '.1'])),
            ])
        signals = {}
        for subject in ('SYNTH_1', 'SYNTH_2'):
            for derivative, count in (('rois_aal', 116), ('rois_cc200', 200)):
                path = self.root / f'{subject}_{derivative}.1D'
                np.savetxt(path, self.rng.normal(size=(12, count)))
                signals[path.name] = path

        def cached(url, destination, **kwargs):
            return phenotype if url.endswith('.csv') else signals[url.rsplit('/', 1)[-1]]

        output = self.root / 'abide'
        args = prepare_abide.parse_args(['--atlas', 'both', '--output-dir', str(output),
                                         '--download-dir', str(self.root / 'cache')])
        with patch.object(prepare_abide, 'download_file', side_effect=cached), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(prepare_abide.prepare(args), 0)
        for atlas, nodes in (('aal116', 116), ('cc200', 200)):
            payload = np.load(output / f'abide_{atlas}.npy', allow_pickle=True).item()
            np.testing.assert_array_equal(payload['label'], [1, 0])
            np.testing.assert_array_equal(payload['subject_id'], ['SYNTH_1', 'SYNTH_2'])
            self.assertEqual(payload['corr'].shape, (2, nodes, nodes))


if __name__ == '__main__':
    unittest.main()
