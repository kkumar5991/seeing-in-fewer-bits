"""Atomic per-question checkpoints; safe under SIGKILL as well as graceful stops."""
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Checkpoints:
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.signature = digest(identity)
        identity_path = self.root / 'identity.json'
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError('Checkpoint identity changed: use a new output directory')
        else:
            if list(self.root.glob('records/*.json')):
                raise ValueError('Records exist without identity')
            atomic_json(identity_path, identity)

    def path(self, uid):
        return self.root / 'records' / (digest(uid) + '.json')

    def get(self, uid):
        path = self.path(uid)
        if not path.exists():
            return None
        value = json.loads(path.read_text())
        if value['signature'] != self.signature or value['row']['uid'] != uid:
            raise ValueError('Corrupt or incompatible checkpoint: ' + str(path))
        return value

    def put(self, row, feature):
        atomic_json(self.path(row['uid']), {'signature': self.signature, 'row': row, 'feature': feature})
