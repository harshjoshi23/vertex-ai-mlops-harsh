import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from evidence import build, verify


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.policy = {'metric': 'au_prc', 'minimum': '0.80', 'max_regression': '0.02'}
        for name, score in [('baseline', .84), ('candidate', .83)]:
            (self.root / (name + '.json')).write_text(json.dumps({'dataset_id': 'fixture-v1', 'metrics': {'au_prc': score}}))
        (self.root / 'model.bin').write_bytes(b'synthetic model fixture')

    def create(self):
        return build(self.root/'baseline.json', self.root/'candidate.json', self.root/'model.bin', self.root/'bundle', self.policy)

    def test_deterministic_bundle_and_recomputed_verification(self):
        expected = self.create()
        self.assertEqual(verify(self.root/'bundle'), expected)
        other = build(self.root/'baseline.json', self.root/'candidate.json', self.root/'model.bin', self.root/'other', self.policy)
        self.assertEqual(other, expected)
        with self.assertRaises(ValueError):
            self.create()

    def test_tampered_model_and_decision_are_rejected(self):
        self.create()
        model = self.root/'bundle/model.bin'
        original = model.read_bytes()
        model.write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            verify(self.root/'bundle')
        model.write_bytes(original)
        path = self.root/'bundle/manifest.json'
        manifest = json.loads(path.read_text())
        manifest['decision']['passed'] = False
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'decision'):
            verify(self.root/'bundle')

    def test_blocked_candidate_cli_retains_evidence_without_eligibility(self):
        (self.root/'candidate.json').write_text(json.dumps({'dataset_id': 'fixture-v1', 'metrics': {'au_prc': .70}}))
        command = [sys.executable, str(Path(__file__).with_name('evidence.py')), 'build', str(self.root/'baseline.json'), str(self.root/'candidate.json'), str(self.root/'model.bin'), str(self.root/'bundle'), '--metric', 'au_prc', '--minimum', '0.80', '--max-regression', '0.02']
        result = subprocess.run(command, cwd='/', capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(verify(self.root/'bundle')['registration_preview']['eligible'])
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('evidence.py')), 'verify', str(self.root/'bundle')], cwd='/', capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)


    def test_malformed_manifests_fail_cleanly_in_cli(self):
        self.create()
        path = self.root/'bundle/manifest.json'
        valid = json.loads(path.read_text())
        cases = [[], None, {'schema_version': True},
                 dict(valid, schema_version=True), dict(valid, unexpected='field'),
                 dict(valid, policy=[]), dict(valid, sha256=[])]
        numeric_decision = json.loads(json.dumps(valid))
        numeric_decision['decision']['passed'] = 1
        cases.append(numeric_decision)
        texts = [json.dumps(case) for case in cases]
        texts.append(path.read_text().replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'))
        for text in texts:
            with self.subTest(text=text):
                path.write_text(text)
                result = subprocess.run([sys.executable, str(Path(__file__).with_name('evidence.py')), 'verify', str(self.root/'bundle')], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn('Traceback', result.stderr)



    def test_invalid_build_leaves_no_bundle_or_staging_directory(self):
        (self.root/'candidate.json').write_text('{invalid')
        before = set(self.root.iterdir())
        with self.assertRaises(ValueError):
            self.create()
        self.assertEqual(set(self.root.iterdir()), before)

    def test_portable_demo_cli(self):
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('evidence_demo.py'))], cwd='/', capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        scenarios = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([row['exit_code'] for row in scenarios], [0, 1, 2])



    def test_verification_evaluates_the_hashed_snapshot(self):
        import evidence
        self.create()
        original_decision = evidence.decision
        candidate = self.root/'bundle/candidate.json'

        def mutate_then_evaluate(root, policy):
            candidate.write_text(json.dumps({'dataset_id': 'fixture-v1', 'metrics': {'au_prc': .10}}))
            return original_decision(root, policy)

        with patch.object(evidence, 'decision', side_effect=mutate_then_evaluate):
            result = verify(self.root/'bundle')
        self.assertTrue(result['decision']['passed'])
        # A subsequent verification sees the altered source and must fail.
        with self.assertRaisesRegex(ValueError, 'checksum'):
            verify(self.root/'bundle')



    def test_model_artifacts_are_streamed_without_whole_file_reads(self):
        data = b'chunked-model' * 200000
        model = self.root/'model.bin'
        model.write_bytes(data)
        original = Path.read_bytes

        def bounded_reads(path):
            if path.name == 'model.bin':
                raise AssertionError('model artifacts must not be read wholly into RAM')
            return original(path)

        original_open = Path.open
        sizes = []

        class BoundedReader:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def read(self, size=-1):
                sizes.append(size)
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError('unbounded model read')
                return self.stream.read(size)

        def open_artifact(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            return BoundedReader(stream) if path.name == 'model.bin' and args == ('rb',) else stream

        with patch.object(Path, 'read_bytes', bounded_reads), patch.object(Path, 'open', open_artifact):
            manifest = self.create()
            self.assertEqual(verify(self.root/'bundle'), manifest)
        self.assertGreaterEqual(len(sizes), 6)
        import hashlib
        self.assertEqual(manifest['sha256']['model.bin'], hashlib.sha256(data).hexdigest())
        self.assertEqual((self.root/'bundle/model.bin').read_bytes(), data)


if __name__ == '__main__':
    unittest.main()
