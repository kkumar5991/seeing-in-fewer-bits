import importlib.util
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/exp'))
from durable import Checkpoints, atomic_json
from run_durable import validate_audit


def test_restart_ignores_uncommitted_tmp(tmp_path):
    s = Checkpoints(tmp_path, {'config': 'a'})
    s.put({'uid': 'a', 'score': 1}, [1.0, 2.0])
    s.path('b').with_suffix('.json.tmp').write_text('{partial')
    restarted = Checkpoints(tmp_path, {'config': 'a'})
    assert restarted.get('a')['feature'] == [1, 2]
    assert restarted.get('b') is None
    restarted.put({'uid': 'b', 'score': 0}, [0.0, 1.0])
    assert restarted.get('b')['row']['score'] == 0


def test_identity_and_corruption_rejected(tmp_path):
    s = Checkpoints(tmp_path, {'data': 'a'})
    with pytest.raises(ValueError): Checkpoints(tmp_path, {'data': 'b'})
    s.put({'uid': 'x'}, [1])
    v = json.loads(s.path('x').read_text()); v['row']['uid'] = 'wrong'
    atomic_json(s.path('x'), v)
    with pytest.raises(ValueError): s.get('x')


def test_nan_does_not_commit(tmp_path):
    s = Checkpoints(tmp_path, {})
    with pytest.raises(ValueError): s.put({'uid': 'a'}, [float('nan')])
    assert s.get('a') is None


def test_placement_audit():
    validate_audit({'linear_counts': {'vision': {'Linear': 162}, 'language': {'Linear4bit': 196}}}, 'vision16')
    with pytest.raises(ValueError):
        validate_audit({'linear_counts': {'vision': {'Linear4bit': 162}, 'language': {'Linear4bit': 196}}}, 'vision16')
