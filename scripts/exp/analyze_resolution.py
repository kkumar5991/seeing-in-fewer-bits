"""Held-out paired component effects and resolution interactions, image-clustered CIs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from durable import atomic_json, digest


def interval(frame, values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=float)
    keys = frame.dataset.astype(str) + ':' + frame.image_id.astype(str)
    groups = [np.flatnonzero(keys.to_numpy() == key) for key in sorted(keys.unique())]
    rng = np.random.default_rng(seed)
    boot = np.array([values[np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])].mean()
                     for _ in range(n_boot)])
    return {'effect_pts': 100 * values.mean(), 'ci_low': 100 * np.quantile(boot, .025),
            'ci_high': 100 * np.quantile(boot, .975), 'n': len(values), 'images': len(groups)}


def load_cell(task):
    root = Path('outputs/exp_resolution') / task['name']
    complete = json.loads((root / 'complete.json').read_text())
    frame = pd.read_json(root / (task['precision'] + '.jsonl'), lines=True, dtype={'uid': str, 'image_id': str})
    if len(frame) != complete['n'] or frame.uid.duplicated().any():
        raise ValueError('Incomplete cell: ' + task['name'])
    return frame.set_index('uid').sort_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n-boot', type=int, default=2000)
    a = p.parse_args()
    tasks = json.loads(Path('configs/exp/resolution/tasks.json').read_text())
    cells = {t['name']: load_cell(t) for t in tasks}
    rows, resources, interactions = [], [], []
    for model in ['qwen25vl7b', 'qwen3vl8b']:
        deltas = {}
        for tokens in [256, 512, 1024]:
            ref = cells[f'{model}_t{tokens}_16bit']
            ref = ref[ref.fold == 'test']
            for variant in ['16bit', 'nf4', 'vision16', 'vision4']:
                full = cells[f'{model}_t{tokens}_{variant}']
                if not set(ref.index).issubset(full.index):
                    raise ValueError('Unpaired cells')
                frame = full.loc[ref.index]
                delta = ref.score - frame.score
                deltas[tokens, variant] = delta
                resources.append({'model': model, 'tokens': tokens, 'variant': variant,
                    'n': len(frame), 'accuracy': frame.score.mean(), 'latency_mean_s': frame.latency_s.mean(),
                    'input_tokens_mean': frame.n_input_tokens.mean(),
                    'peak_mem_GiB': frame.peak_mem_bytes.max()/1024**3})
                if variant == '16bit': continue
                for label, mask in [('overall', np.ones(len(ref), bool))] + [
                    (d, ref.dataset.eq(d).to_numpy()) for d in sorted(ref.dataset.unique())]:
                    rows.append({'model': model, 'tokens': tokens, 'variant': variant, 'group': label,
                        **interval(ref[mask], delta[mask], a.n_boot)})
            # Positive means protecting vision improves accuracy relative to uniform NF4.
            gain = cells[f'{model}_t{tokens}_vision16'].loc[ref.index].score - cells[f'{model}_t{tokens}_nf4'].loc[ref.index].score
            rows.append({'model': model, 'tokens': tokens, 'variant': 'vision16_minus_nf4', 'group': 'overall',
                         **interval(ref, gain, a.n_boot)})
        for variant in ['nf4', 'vision16', 'vision4']:
            change = deltas[1024, variant] - deltas[256, variant]
            assert not change.isna().any()
            interactions.append({'model': model, 'variant': variant, 'contrast': 'loss_1024_minus_loss_256',
                                 **interval(ref.loc[change.index], change, a.n_boot)})
    out = Path('outputs/exp_resolution_analysis');out.mkdir(exist_ok=True)
    for name, values in [('effects', rows), ('resources', resources), ('interactions', interactions)]:
        pd.DataFrame(values).to_csv(out / (name + '.csv'), index=False)
    (out / 'report.md').write_text('# Resolution factorial: held-out test fold\n\n'
        'Positive loss = 16-bit score minus variant score at the same resolution. '
        'CIs are pointwise 95% image-clustered paired bootstrap intervals; exploratory contrasts '
        'are not multiplicity-adjusted. Do not claim significance across the entire grid.\n\n'
        + pd.DataFrame(rows).round(4).to_markdown(index=False) + '\n\n## Resolution interaction\n\n'
        + pd.DataFrame(interactions).round(4).to_markdown(index=False) + '\n\n## A100 resources\n\n'
        + pd.DataFrame(resources).round(4).to_markdown(index=False))
    print(out / 'report.md')


if __name__ == '__main__': main()
