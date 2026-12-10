"""Fail closed if the rebuilt study differs from the canonical questions/folds."""
import hashlib
import json
from pathlib import Path


def verify():
    main = [json.loads(x) for x in Path('data/main/manifest.jsonl').read_text().splitlines()]
    pilot = [json.loads(x) for x in Path('data/pilot/manifest.jsonl').read_text().splitlines()]
    m = hashlib.sha256('\n'.join(sorted(f"{r['uid']}\t{r['fold']}" for r in main)).encode()).hexdigest()
    p = hashlib.sha256('\n'.join(sorted(r['uid'] for r in pilot)).encode()).hexdigest()
    print('main', len(main), m, 'pilot', len(pilot), p, flush=True)
    assert len(main) == 2984 and m == 'e71e448e2533fd437862561ac81950089bc4f695256a2ac12096d88bb550483f', 'Main fingerprint mismatch; do not launch GPU jobs'
    assert len(pilot) == 100 and p == 'e2c86655e97e3ac6a9f764ee1c78cf0bea17229d1565467b2daa1e724902d303', 'Pilot fingerprint mismatch'
    groups = {}
    for r in main:
        key = (r['dataset'], str(r['image_id']))
        assert groups.setdefault(key, r['fold']) == r['fold'], 'Image leakage'
        assert (Path('data/main') / r['image_path']).is_file()
    print('CANONICAL_DATA_PASS', flush=True)


if __name__ == '__main__':
    verify()
