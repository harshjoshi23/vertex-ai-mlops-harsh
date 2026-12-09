"""Offline release evidence demo: pass, block, then reject a tampered model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def invoke(*args, expected=0):
    result = subprocess.run([sys.executable, str(HERE/'evidence.py'), *map(str, args)],
                            capture_output=True, text=True, timeout=15)
    if result.returncode != expected:
        raise RuntimeError(f'Unexpected exit {result.returncode}: {result.stderr}')
    return result


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name, value in [('baseline', .84), ('passing', .83), ('blocked', .70)]:
            (root/(name+'.json')).write_text(json.dumps({'dataset_id': 'synthetic-demo-v1', 'metrics': {'au_prc': value}}))
        (root/'model.bin').write_bytes(b'synthetic demo fixture, not a trained model')
        for name, exit_code in [('passing', 0), ('blocked', 1)]:
            invoke('build', root/'baseline.json', root/(name+'.json'), root/'model.bin', root/name,
                   '--metric', 'au_prc', '--minimum', '0.80', '--max-regression', '0.02', expected=exit_code)
            result = invoke('verify', root/name, expected=exit_code)
            eligible = json.loads(result.stdout)['registration_preview']['eligible']
            if eligible is not (exit_code == 0):
                raise RuntimeError('Inconsistent eligibility')
            print(json.dumps({'scenario': name, 'exit_code': exit_code, 'eligible': eligible}))
        (root/'passing/model.bin').write_bytes(b'tampered')
        result = invoke('verify', root/'passing', expected=2)
        if 'checksum mismatch' not in result.stderr:
            raise RuntimeError('Expected checksum failure')
        print(json.dumps({'scenario': 'tampered', 'exit_code': 2, 'rejected': True}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
