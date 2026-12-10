"""Run a factorial cell with atomic per-question checkpoints and identity-checked resume.
SIGUSR1/SIGTERM request a stop after the active question; SIGKILL loses at most that question.
"""
import argparse
import fcntl
import json
import os
import platform
import signal
import subprocess
import time
from pathlib import Path

from durable import Checkpoints, atomic_json, digest


def validate_audit(audit, variant):
    counts = audit['linear_counts']
    for comp, quantized in [('vision', variant in ('nf4', 'vision4')),
                            ('language', variant in ('nf4', 'vision16'))]:
        got = counts.get(comp, {})
        if not got or sum(got.values()) == 0:
            raise ValueError(f'Missing {comp} audit')
        if quantized and (got.get('Linear4bit', 0) == 0 or got.get('Linear', 0)):
            raise ValueError(f'Expected fully quantized {comp}: {got}')
        if not quantized and any(k != 'Linear' and v for k, v in got.items()):
            raise ValueError(f'Unexpected quantization in {comp}: {got}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--precision', choices=['16bit', 'nf4'], required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--stop-after', type=int, help='Controlled interruption for restart verification')
    parser.add_argument('--output-suffix', default='')
    args = parser.parse_args()
    import torch
    import transformers
    import bitsandbytes
    from fewerbits.config import load_config
    from fewerbits.data import read_manifest, load_image
    from fewerbits.model import VQAModel
    from fewerbits.scoring import score
    cfg = load_config(args.config)
    records = read_manifest(Path(cfg['paths']['data_dir']) / 'manifest.jsonl')
    fold = cfg.get('experiment', {}).get('fold', 'all')
    records = [r for r in records if fold == 'all' or r.get('fold') == fold][:args.limit]
    if not records or len({r['uid'] for r in records}) != len(records):
        raise ValueError('Empty or duplicate manifest')
    out = Path(cfg['paths']['outputs_dir'] + args.output_suffix)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    code = {p: digest(Path(p).read_text()) for p in [__file__, 'scripts/exp/durable.py',
            'src/fewerbits/model.py', 'src/fewerbits/scoring.py', 'src/fewerbits/data.py']}
    identity = {'config': cfg, 'precision': args.precision, 'records': digest(records),
                'n': len(records), 'code': code, 'torch': torch.__version__,
                'transformers': transformers.__version__, 'bitsandbytes': bitsandbytes.__version__}
    store = Checkpoints(out / 'checkpoints', identity)
    todo = [r for r in records if store.get(r['uid']) is None]
    if not todo and (out / 'complete.json').exists():
        print('COMPLETE: identity verified; no model loaded', flush=True)
        return
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    for sig in [signal.SIGTERM, signal.SIGUSR1, signal.SIGINT]:
        signal.signal(sig, stop)
    def should_stop():
        marker = os.environ.get('EXP_STOP_FILE')
        return stopping or bool(marker and Path(marker).exists())
    print(f'{len(records)-len(todo)} committed; {len(todo)} remaining', flush=True)
    gen = cfg['generation']
    vqa = VQAModel(cfg['model']['id'], args.precision,
        processor_kwargs=cfg['model'].get('processor_kwargs'),
        skip_modules=cfg['quantization'].get('skip_modules'),
        nf4_double_quant=cfg['quantization'].get('nf4_double_quant', False),
        attn_implementation=cfg['model'].get('attn_implementation', 'sdpa'),
        prompt_suffix=gen['prompt_suffix'], max_new_tokens=gen['max_new_tokens'],
        repetition_penalty=gen.get('repetition_penalty', 1.0))
    audit = vqa.describe()
    validate_audit(audit, cfg['experiment']['variant'])
    if should_stop():
        raise SystemExit(75)
    if todo:
        for _ in range(gen.get('warmup_steps', 2)):
            vqa.answer(load_image(todo[0], Path(cfg['paths']['data_dir'])), todo[0]['question'])
    torch.cuda.reset_peak_memory_stats()
    attempt = {'job_id': os.environ.get('SLURM_JOB_ID'), 'host': platform.node(),
               'gpu': torch.cuda.get_device_name(0), 'started': time.time(), 'model': audit}
    atomic_json(out / f'attempt-{time.time_ns()}.json', attempt)
    for i, rec in enumerate(todo, 1):
        if should_stop():
            raise SystemExit(75)
        result = vqa.answer(load_image(rec, Path(cfg['paths']['data_dir'])), rec['question'])
        feature = result.pop('hidden_state').tolist()
        row = {k: rec[k] for k in ['uid', 'dataset', 'capability', 'image_id', 'fold', 'question']}
        row.update(result)
        row['score'] = score(rec['dataset'], result['raw_prediction'], rec['answers'])
        row['peak_mem_bytes'] = torch.cuda.max_memory_allocated()
        store.put(row, feature)
        print(f'COMMITTED {len(records)-len(todo)+i}/{len(records)} {rec["uid"]}', flush=True)
        if args.stop_after and i >= args.stop_after:
            raise SystemExit(75)
    # Derived files are rebuilt from committed records; no append or partial-line recovery needed.
    values = [store.get(r['uid']) for r in records]
    tmp = out / (args.precision + '.jsonl.tmp')
    with tmp.open('w') as f:
        for v in values:
            f.write(json.dumps(v['row'], allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out / (args.precision + '.jsonl'))
    from fewerbits.features import write_shard
    import numpy as np
    write_shard(out / 'features' / args.precision, [r['uid'] for r in records],
                [np.array(v['feature'], dtype=np.float32) for v in values])
    atomic_json(out / (args.precision + '.meta.json'), {'identity': identity, 'model': audit,
        'n_records': len(records), 'environment': {'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'transformers': transformers.__version__},
        'inference_peak_mem_bytes': max(v['row']['peak_mem_bytes'] for v in values)})
    atomic_json(out / 'complete.json', {'signature': store.signature, 'n': len(records)})
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
