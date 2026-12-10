"""Compare binary sensitivity and signed gain objectives on identical inference-time features.
Train only on train; select only on val; report test once, including val-fixed thresholds.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fewerbits.features import load_features
from fewerbits.routing import CONF_COLS, bootstrap_budget, routing_curve, expected_top_sum
from durable import Checkpoints, atomic_json, digest

BUDGETS = [.1, .2, .3]


def select_candidate(candidates, criterion):
    return max(candidates, key=lambda c: (c[criterion], c['name']))


def estimator(cols, hidden, family, regression, strength, seed):
    parts = [('ordinary', make_pipeline(SimpleImputer(), StandardScaler()), cols)]
    if hidden:
        parts.append(('hidden', make_pipeline(StandardScaler(), PCA(n_components=32, random_state=seed)), hidden))
    prep = ColumnTransformer(parts)
    if family == 'linear':
        fit = Ridge(alpha=strength) if regression else LogisticRegression(C=strength, max_iter=3000)
    else:
        cls = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
        fit = cls(max_iter=150, max_depth=3, l2_regularization=strength, random_state=seed)
    return make_pipeline(prep, fit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['qwen25vl7b','qwen3vl8b'], required=True)
    p.add_argument('--n-boot', type=int, default=2000)
    a = p.parse_args()
    base = Path('outputs/exp_resolution')
    lowdir = base / f'{a.model}_t1024_nf4'
    refdir = base / f'{a.model}_t1024_16bit'
    for d in [lowdir, refdir]:
        assert (d/'complete.json').exists(), 'Inference incomplete'
    frame = pd.read_json(lowdir/'nf4.jsonl', lines=True, dtype={'uid': str, 'image_id': str}).sort_values('uid').reset_index(drop=True)
    ref = pd.read_json(refdir/'16bit.jsonl', lines=True, dtype={'uid': str, 'image_id': str}).set_index('uid')
    assert set(frame.uid) == set(ref.index) and not frame.uid.duplicated().any()
    frame['delta'] = frame.uid.map(ref.score) - frame.score
    frame['latency_ref'] = frame.uid.map(ref.latency_s)
    frame['question_words'] = frame.question.str.split().str.len()
    frame['log_input_tokens'] = np.log1p(frame.n_input_tokens)
    _, h = load_features(lowdir, 'nf4', frame.uid.tolist())
    hidden = [f'h{i}' for i in range(h.shape[1])]
    frame = pd.concat([frame, pd.DataFrame(h, columns=hidden)], axis=1)
    train, val, test = [frame[frame.fold.eq(f)].reset_index(drop=True) for f in ['train','val','test']]
    for left, right in [(train,val),(train,test),(val,test)]:
        assert not (set(zip(left.dataset,left.image_id)) & set(zip(right.dataset,right.image_id)))
    out = Path(f'outputs/exp_net_gain_{a.model}');out.mkdir(exist_ok=True)
    identity = {'low':digest((lowdir/'nf4.jsonl').read_text()), 'ref':digest((refdir/'16bit.jsonl').read_text()),
                'code':digest(Path(__file__).read_text())}
    cache = Checkpoints(out/'candidate_checkpoints', identity)
    candidates = []
    for fs in ['conf','conf_question','conf_question_hidden']:
        cols = CONF_COLS + (['question_words','log_input_tokens'] if 'question' in fs else [])
        for regression in [False, True]:
            for family in ['linear','tree']:
                for strength in [.1, 1., 10.]:
                    name = f'{fs}_{regression}_{family}_{strength}'
                    saved = cache.get(name)
                    if saved:
                        candidates.append(saved['row']);continue
                    est = estimator(cols, hidden if 'hidden' in fs else [], family, regression, strength, 0)
                    y = train.delta if regression else train.delta.gt(0).astype(int)
                    est.fit(train, y)
                    def pred(x): return est.predict(x) if regression else est.predict_proba(x)[:,1]
                    vs, ts = pred(val), pred(test)
                    labels = val.delta.gt(0)
                    ap = float(average_precision_score(labels, vs)) if labels.any() else 0.
                    c = {'uid':name,'name':name,'features':fs,'regression':regression,
                         'val_ap':ap,'val_gain':float(routing_curve(vs,val.score,val.delta,[.2])[0]-val.score.mean()),
                         'val':vs.tolist(),'test':ts.tolist()}
                    cache.put(c, [])
                    candidates.append(c)
    policies = {'random':np.zeros(len(test)), 'confidence':-test.first_token_margin.to_numpy(),
                'oracle':test.delta.to_numpy()}
    selected = {}
    for fs in ['conf','conf_question','conf_question_hidden']:
        for objective, regression, criterion in [('binary_ap',False,'val_ap'),('binary_gain',False,'val_gain'),('signed_gain',True,'val_gain')]:
            c = select_candidate([c for c in candidates if c['features']==fs and c['regression']==regression], criterion)
            key = fs + '/' + objective
            selected[key]=c
            policies[key]=np.array(c['test'])
    boot=bootstrap_budget(policies,test.score,test.delta,test.dataset+':'+test.image_id.astype(str),BUDGETS,n_boot=a.n_boot)
    rows,deployed=[] ,[]
    for name,s in policies.items():
        for j,b in enumerate(BUDGETS):
            gain=routing_curve(s,test.score,test.delta,[b])[0]-test.score.mean()
            rows.append({'policy':name,'budget':b,'accuracy':test.score.mean()+gain,'gain_pts':100*gain,
                'ci_low':100*np.quantile(boot[name][:,j],.025),'ci_high':100*np.quantile(boot[name][:,j],.975),
                'cascade_latency_s':test.latency_s.mean()+expected_top_sum(s,test.latency_ref,b*len(test))/len(test),
                'harmful_escalations_expected':expected_top_sum(s,test.delta.lt(0),b*len(test))})
            if name in selected:
                threshold=float(np.quantile(selected[name]['val'],1-b)); mask=s>threshold
                deployed.append({'policy':name,'target_budget':b,'threshold':threshold,'actual_budget':mask.mean(),
                    'accuracy':float(test.score.mean()+(test.delta*mask).mean())})
    comps=[]
    for fs in ['conf','conf_question','conf_question_hidden']:
        for other in ['binary_ap','binary_gain']:
            for j,b in enumerate(BUDGETS):
                diff=boot[fs+'/signed_gain'][:,j]-boot[fs+'/'+other][:,j]
                comps.append({'features':fs,'comparison':'signed_gain - '+other,'budget':b,
                    'ci_low':100*np.quantile(diff,.025),'ci_high':100*np.quantile(diff,.975),
                    'diff_pts':100*(routing_curve(policies[fs+'/signed_gain'],test.score,test.delta,[b])[0]-routing_curve(policies[fs+'/'+other],test.score,test.delta,[b])[0])})
    for name,data in [('budgets',rows),('deployed',deployed),('comparisons',comps)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    atomic_json(out/'selected.json', {k:{q:v for q,v in c.items() if q not in ['test','val']} for k,c in selected.items()})
    preds=test[['uid','dataset','image_id','score','delta']].copy()
    for k,v in policies.items(): preds[k]=v
    preds.to_csv(out/'test_predictions.csv',index=False)
    (out/'report.md').write_text('# Net-gain routing: held-out test\n\nPrimary comparison: conf_question signed_gain vs binary_ap at 20%. '
        'All other feature/objective/budget comparisons are exploratory. No capability or dataset labels are router inputs. '
        'Timing is an offline sum, not measured live-cascade speed.\n\n'+pd.DataFrame(rows).round(4).to_markdown(index=False)
        +'\n\n## Paired objective comparisons\n\n'+pd.DataFrame(comps).round(4).to_markdown(index=False)
        +'\n\n## Validation-fixed thresholds (strict >; ties can reduce routed fraction)\n\n'+pd.DataFrame(deployed).round(4).to_markdown(index=False))
    print(out/'report.md')


if __name__ == '__main__': main()
