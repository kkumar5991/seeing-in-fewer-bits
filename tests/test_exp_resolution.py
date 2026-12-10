import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/exp'))
from resolution_suite import generate
from analyze_resolution import interval
from net_gain_router import select_candidate
from fewerbits.config import load_config


def test_matrix():
    import json
    tasks = json.loads(Path('configs/exp/resolution/tasks.json').read_text())
    assert len(tasks)==24 and len({t['name'] for t in tasks})==24
    for t in tasks:
        cfg=load_config(t['config'])
        assert cfg['paths']['outputs_dir'].startswith('outputs/exp_resolution/')
        assert cfg['model']['processor_kwargs']['max_pixels'] >= cfg['model']['processor_kwargs']['min_pixels']
        assert cfg['experiment']['variant']=='16bit' or t['precision']=='nf4'


def test_constant_paired_effect():
    frame=pd.DataFrame({'dataset':['gqa']*3,'image_id':['a','a','b']})
    result=interval(frame,np.array([.2,.2,.2]),50)
    assert np.isclose(result['effect_pts'],20)
    assert np.isclose(result['ci_low'],20) and np.isclose(result['ci_high'],20)
    assert result['images']==2


def test_selection_ignores_test():
    rows=[{'name':'a','val_gain':.1,'test':[100]}, {'name':'b','val_gain':.2,'test':[-100]}]
    assert select_candidate(rows,'val_gain')['name']=='b'
