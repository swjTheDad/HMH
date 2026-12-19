"""Download selected ModelScope files to an explicit data directory."""
import argparse
import hashlib
import json
import requests
from pathlib import Path
from datetime import datetime, timezone

from modelscope import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow', nargs='+', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        args.model, local_dir=str(args.output), allow_patterns=args.allow,
        max_workers=4,
    )
    verified = []
    response = requests.get(f'https://modelscope.cn/api/v1/models/{args.model}/repo/files',
                            params={'Revision':'master', 'Recursive':'true'}, timeout=30)
    response.raise_for_status()
    metadata = response.json()
    if not metadata.get('Success'):
        raise RuntimeError(f'ModelScope metadata lookup failed: {metadata.get("Message")}')
    for entry in metadata['Data']['Files']:
        local = args.output / entry['Path']
        if entry['Type'] != 'blob' or not local.is_file():
            continue
        digest = hashlib.sha256()
        with local.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8*1024*1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != entry['Sha256']:
            raise RuntimeError(f'ModelScope SHA-256 mismatch: {local}')
        verified.append(dict(file=entry['Path'], bytes=local.stat().st_size,
                             sha256=digest.hexdigest(), modelscope_sha256_match=True))
    (args.output / 'verified_files.json').write_text(json.dumps(verified, indent=2)+'\n')
    record = dict(modelscope_model=args.model, path=str(Path(path).resolve()),
                  allow_patterns=args.allow,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    (args.output / 'download_source.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
