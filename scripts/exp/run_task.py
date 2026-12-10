"""Execute one fixed matrix cell; smoke mode proves a checkpointed restart."""
import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    task = json.loads(Path('configs/exp/resolution/tasks.json').read_text())[a.index]
    cmd = [sys.executable, '-u', 'scripts/exp/run_durable.py', '--config', task['config'],
           '--precision', task['precision']]
    child = None
    def forward(sig, frame):
        if child is not None:
            child.send_signal(signal.SIGUSR1)
    signal.signal(signal.SIGUSR1, forward)
    signal.signal(signal.SIGTERM, forward)
    def run(extra):
        nonlocal child
        child = subprocess.Popen(cmd + extra)
        return child.wait()
    if a.smoke:
        extra = ['--limit', '3', '--output-suffix', '_restartcheck']
        first = run(extra + ['--stop-after', '1'])
        if first not in (0, 75):
            raise SystemExit(first)
        if run(extra):
            raise SystemExit(1)
        if run(extra):
            raise SystemExit(1)
        print('RESTART_CHECK_PASS', flush=True)
    else:
        raise SystemExit(run([]))


if __name__ == '__main__':
    main()
