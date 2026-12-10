"""Generate a fixed 2-model x 3-resolution x 4-placement factorial experiment."""
import argparse
import json
from pathlib import Path
import yaml

MODELS = {'qwen25vl7b': ('configs/main_qwen25vl7b.yaml', 28),
          'qwen3vl8b': ('configs/main.yaml', 32)}
VARIANTS = {'16bit': ('16bit', None), 'nf4': ('nf4', None),
            'vision16': ('nf4', ['visual']), 'vision4': ('nf4', ['language_model'])}


def generate(root='configs/exp/resolution'):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for model, (base, patch) in MODELS.items():
        for tokens in [256, 512, 1024]:
            for variant, (precision, skip) in VARIANTS.items():
                name = f'{model}_t{tokens}_{variant}'
                config = root / (name + '.yaml')
                config.write_text(yaml.safe_dump({
                    'base': '../../../' + base,
                    'model': {'processor_kwargs': {'min_pixels': 256 * patch**2,
                                                  'max_pixels': tokens * patch**2}},
                    'quantization': {'skip_modules': skip},
                    'paths': {'data_dir': 'data/main', 'outputs_dir': 'outputs/exp_resolution/' + name},
                    'experiment': {'variant': variant, 'tokens': tokens, 'fold': 'all'},
                }, sort_keys=False))
                tasks.append({'config': str(config), 'precision': precision, 'name': name})
    (root / 'tasks.json').write_text(json.dumps(tasks, indent=2) + '\n')
    return tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='configs/exp/resolution')
    args = parser.parse_args()
    print(f'Generated {len(generate(args.root))} cells')
