"""Offline, unsigned release evidence bundles. No cloud resources are created."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile

from check import unique_json_object

HERE = Path(__file__).resolve().parent
FILES = ('baseline.json', 'candidate.json', 'model.bin')


def copy_and_hash(source, destination):
    """Snapshot artifact bytes in bounded chunks; hash exactly copied bytes."""
    checksum = hashlib.sha256()
    with Path(source).open('rb') as reader, Path(destination).open('xb') as writer:
        while chunk := reader.read(1024 * 1024):
            writer.write(chunk)
            checksum.update(chunk)
    return checksum.hexdigest()


def decision(root, policy):
    if not isinstance(policy, dict) or set(policy) != {'metric', 'minimum', 'max_regression'}:
        raise ValueError('invalid policy fields')
    if not all(isinstance(v, str) and v and not v.startswith('-') for v in policy.values()):
        raise ValueError('policy values must be nonempty strings without option prefixes')
    result = subprocess.run(
        [sys.executable, str(HERE / 'check.py'), str(root / 'baseline.json'),
         str(root / 'candidate.json'), '--metric', policy['metric'],
         '--minimum', policy['minimum'], '--max-regression', policy['max_regression']],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode not in (0, 1):
        raise ValueError('invalid evaluation inputs: ' + result.stderr.strip())
    return json.loads(result.stdout)


def build(baseline, candidate, model, destination, policy):
    # Snapshot inputs before evaluation: evaluated bytes equal bundled bytes.
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary) / 'bundle'
        root.mkdir()
        hashes = {name: copy_and_hash(source, root / name)
                  for name, source in zip(FILES, (baseline, candidate, model))}
        report = decision(root, policy)
        manifest = {
            'schema_version': 1, 'policy': policy, 'decision': report,
            'sha256': hashes,
            'registration_preview': {'dry_run': True, 'eligible': report['passed'],
                                     'artifact_sha256': hashes['model.bin']},
        }
        (root / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
        # Never overwrite a previous evidence directory.
        if destination.exists():
            raise ValueError('destination already exists')
        root.rename(destination)
    return manifest


def verify(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(), object_pairs_hook=unique_json_object)
    required = {'schema_version', 'policy', 'decision', 'sha256', 'registration_preview'}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise ValueError('invalid evidence manifest fields')
    if type(manifest['schema_version']) is not int or manifest['schema_version'] != 1:
        raise ValueError('unsupported evidence schema version')
    hashes = manifest['sha256']
    if not isinstance(hashes, dict) or set(hashes) != set(FILES):
        raise ValueError('invalid artifact hash fields')
    if not all(isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) for v in hashes.values()):
        raise ValueError('invalid artifact hash format')
    # Evaluate precisely the copied bytes that were hashed, even if the
    # caller's directory changes while the policy subprocess starts.
    with tempfile.TemporaryDirectory() as temporary:
        snapshot_root = Path(temporary)
        for name in FILES:
            checksum = copy_and_hash(root / name, snapshot_root / name)
            if checksum != manifest['sha256'][name]:
                raise ValueError('artifact checksum mismatch: ' + name)
        report = decision(snapshot_root, manifest['policy'])
    if json.dumps(report, sort_keys=True) != json.dumps(manifest['decision'], sort_keys=True):
        raise ValueError('release decision mismatch')
    expected = {'dry_run': True, 'eligible': report['passed'],
                'artifact_sha256': manifest['sha256']['model.bin']}
    if json.dumps(manifest['registration_preview'], sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('registration preview mismatch')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('build')
    for name in ('baseline', 'candidate', 'model', 'destination'):
        create.add_argument(name, type=Path)
    for name in ('metric', 'minimum', 'max-regression'):
        create.add_argument('--' + name, required=True)
    check = commands.add_parser('verify')
    check.add_argument('bundle', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'build':
            policy = {k: getattr(args, k) for k in ('metric', 'minimum', 'max_regression')}
            result = build(args.baseline, args.candidate, args.model, args.destination, policy)
        else:
            result = verify(args.bundle)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
    return 0 if result['decision']['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
