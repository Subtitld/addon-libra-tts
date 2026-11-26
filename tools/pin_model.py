"""Write libra_addon/pins.json: every file the add-on downloads, pinned.

    python tools/pin_model.py [REVISION]

Without a revision, pins Ekam/Libra-TTS's current head. Sizes and sha256 come
from Hugging Face's LFS metadata; the small files that are not in LFS are
downloaded and hashed. The OpenJTalk dictionary (for Japanese) is pinned to
pyopenjtalk 0.4.1's release, the one its own code downloads.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from libra_addon.engine import FILES  # noqa: E402

REPO = 'Ekam/Libra-TTS'
JTALK_URL = 'https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz'


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def main() -> int:
    revision = sys.argv[1] if len(sys.argv) > 1 else json.loads(get(f'https://huggingface.co/api/models/{REPO}'))['sha']
    tree = {item['path']: item for item in json.loads(get(
        f'https://huggingface.co/api/models/{REPO}/tree/{revision}?recursive=1'))}
    files = []
    for path in FILES:
        meta = tree[path]
        lfs = meta.get('lfs') or {}
        sha = lfs.get('oid') or lfs.get('sha256')
        if not sha:
            data = get(f'https://huggingface.co/{REPO}/resolve/{revision}/{path}')
            if len(data) != meta['size']:
                raise SystemExit(f'{REPO}/{path}: got {len(data)} bytes, the tree says {meta["size"]}')
            sha = hashlib.sha256(data).hexdigest()
        files.append({'path': path, 'size': meta['size'], 'sha256': sha})
    print(f"{REPO}: {len(files)} files, {sum(f['size'] for f in files) / 1e6:.0f} MB at {revision}")
    jtalk = get(JTALK_URL)
    out = {
        'model': {'repo': REPO, 'revision': revision, 'files': files},
        'jtalk': {'files': [{'path': 'open_jtalk_dic_utf_8-1.11.tar.gz', 'url': JTALK_URL, 'size': len(jtalk),
                             'sha256': hashlib.sha256(jtalk).hexdigest()}]},
    }
    print(f'OpenJTalk dictionary: {len(jtalk) / 1e6:.0f} MB')
    (HERE / 'libra_addon' / 'pins.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
