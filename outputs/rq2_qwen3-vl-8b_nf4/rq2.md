# RQ2: routing nf4 -> 16bit, Qwen3-VL-8B

Config `configs/main.yaml`. Label: sensitive = s_16bit - s_nf4 > 0. Router inputs: nf4 answer confidence, final-token hidden state, question metadata. Fit on train, selected on val PR-AUC, reported on test.

## Folds

| fold   |    n |   sensitive |   improved |   acc_16bit |   acc_low |   sensitive_pct |
|:-------|-----:|------------:|-----------:|------------:|----------:|----------------:|
| test   |  598 |          25 |         13 |       0.746 |     0.729 |           4.181 |
| train  | 1790 |          68 |         58 |       0.759 |     0.755 |           3.799 |
| val    |  596 |          24 |         13 |       0.78  |     0.765 |           4.027 |

## Feature ablation (each row: best grid point on val)

Learned router = best val PR-AUC: **conf+meta / gbt**. Test base rate (PR-AUC of a random scorer): 0.042. `test_area_vs_oracle`: area between the policy's and random's routing curves over all budgets, as a fraction of the oracle's (1 = oracle, 0 = random).

| features         | model   | params                              |   val_pr_auc |   test_pr_auc |   test_roc_auc |   predict_ms_per_q |   test_area_vs_oracle |   test_acc@10% |   test_acc@20% |   test_acc@30% |
|:-----------------|:--------|:------------------------------------|-------------:|--------------:|---------------:|-------------------:|----------------------:|---------------:|---------------:|---------------:|
| conf             | lr      | {'C': 0.1}                          |        0.144 |         0.241 |          0.852 |              0.005 |                 0.336 |         73.997 |         74.331 |         74.9   |
| conf             | gbt     | {'lr': 0.05, 'depth': 3}            |        0.161 |         0.158 |          0.821 |              0.009 |                 0.305 |         73.545 |         74.047 |         75     |
| meta             | lr      | {'C': 0.1}                          |        0.051 |         0.054 |          0.553 |              0.01  |                 0.053 |         73.278 |         73.45  |         73.88  |
| meta             | gbt     | {'lr': 0.05, 'depth': 2}            |        0.063 |         0.052 |          0.526 |              0.011 |                 0.022 |         73.428 |         73.702 |         73.672 |
| hidden           | lr      | {'C': 10.0, 'pca': 64}              |        0.151 |         0.077 |          0.601 |              0.089 |                 0.057 |         73.545 |         73.763 |         73.829 |
| hidden           | gbt     | {'lr': 0.05, 'depth': 3, 'pca': 16} |        0.128 |         0.114 |          0.698 |              0.202 |                 0.233 |         73.779 |         73.712 |         74.615 |
| conf+meta        | lr      | {'C': 0.1}                          |        0.131 |         0.253 |          0.854 |              0.019 |                 0.341 |         74.08  |         74.498 |         74.9   |
| conf+meta        | gbt     | {'lr': 0.1, 'depth': 2}             |        0.177 |         0.196 |          0.831 |              0.015 |                 0.295 |         73.595 |         74.883 |         74.783 |
| conf+meta+hidden | lr      | {'C': 0.1, 'pca': 16}               |        0.127 |         0.219 |          0.833 |              0.091 |                 0.344 |         73.93  |         74.381 |         75.167 |
| conf+meta+hidden | gbt     | {'lr': 0.1, 'depth': 2, 'pca': 64}  |        0.158 |         0.184 |          0.82  |              0.132 |                 0.311 |         73.813 |         74.097 |         74.682 |

## Matched budgets (test)

always-nf4: 72.94, always-16bit: 74.65. Gain = accuracy minus always-nf4, in points, with a 95% CI from a bootstrap over images (2000 resamples). Latency: expected seconds per question for the cascade (nf4 for every question, plus 16bit for routed ones), router cost excluded (see `predict_ms_per_q`).

| policy         |   budget_pct |   accuracy |   gain_pts |   gain_ci_low |   gain_ci_high |   pct_of_oracle_gain |   precision |   recall |   latency_s_per_q |   area_vs_oracle |
|:---------------|-------------:|-----------:|-----------:|--------------:|---------------:|---------------------:|------------:|---------:|------------------:|-----------------:|
| random         |           10 |     73.114 |      0.171 |         0.008 |          0.332 |                5.258 |       0.042 |    0.1   |             0.292 |            0     |
| random         |           20 |     73.284 |      0.341 |         0.017 |          0.663 |               10.515 |       0.042 |    0.2   |             0.312 |            0     |
| random         |           30 |     73.455 |      0.512 |         0.025 |          0.995 |               15.773 |       0.042 |    0.3   |             0.331 |            0     |
| question type  |           10 |     73.336 |      0.393 |         0     |          0.874 |               12.113 |       0.039 |    0.094 |             0.286 |           -0.041 |
| question type  |           20 |     73.685 |      0.742 |         0.066 |          1.527 |               22.858 |       0.055 |    0.263 |             0.3   |           -0.041 |
| question type  |           30 |     73.678 |      0.735 |        -0.167 |          1.725 |               22.666 |       0.048 |    0.344 |             0.315 |           -0.041 |
| nf4 confidence |           10 |     73.846 |      0.903 |        -0.203 |          1.904 |               27.835 |       0.201 |    0.48  |             0.29  |            0.235 |
| nf4 confidence |           20 |     73.846 |      0.903 |        -0.356 |          2.144 |               27.835 |       0.125 |    0.6   |             0.309 |            0.235 |
| nf4 confidence |           30 |     74.348 |      1.405 |         0.103 |          2.85  |               43.299 |       0.1   |    0.72  |             0.328 |            0.235 |
| learned        |           10 |     73.595 |      0.652 |        -0.196 |          1.669 |               20.103 |       0.184 |    0.44  |             0.293 |            0.295 |
| learned        |           20 |     74.883 |      1.94  |         0.684 |          3.295 |               59.794 |       0.167 |    0.8   |             0.315 |            0.295 |
| learned        |           30 |     74.783 |      1.839 |         0.419 |          3.202 |               56.701 |       0.117 |    0.84  |             0.333 |            0.295 |
| oracle         |           10 |     76.187 |      3.244 |         1.968 |          4.636 |              100     |       0.418 |    1     |             0.292 |            1     |
| oracle         |           20 |     76.187 |      3.244 |         1.968 |          4.636 |              100     |       0.209 |    1     |             0.312 |            1     |
| oracle         |           30 |     76.187 |      3.244 |         1.968 |          4.636 |              100     |       0.139 |    1     |             0.331 |            1     |

## Learned vs baselines (paired bootstrap, test)

| comparison               |   budget_pct |   diff_pts |   ci_low |   ci_high |   p_boot |
|:-------------------------|-------------:|-----------:|---------:|----------:|---------:|
| learned - random         |           10 |      0.482 |   -0.272 |     1.404 |    0.187 |
| learned - random         |           20 |      1.599 |    0.592 |     2.719 |    0     |
| learned - random         |           30 |      1.328 |    0.301 |     2.315 |    0.011 |
| learned - question type  |           10 |      0.259 |   -0.549 |     1.248 |    0.432 |
| learned - question type  |           20 |      1.198 |    0.216 |     2.305 |    0.019 |
| learned - question type  |           30 |      1.104 |   -0     |     2.231 |    0.051 |
| learned - nf4 confidence |           10 |     -0.251 |   -1.178 |     0.918 |    0.923 |
| learned - nf4 confidence |           20 |      1.037 |    0.101 |     2.224 |    0.038 |
| learned - nf4 confidence |           30 |      0.435 |   -0.368 |     1.094 |    0.4   |

## Deployed thresholds (set on val, applied to test)

| policy         |   target_pct |   threshold |   routed_test_pct |   accuracy |   gain_pts |   precision |   recall |
|:---------------|-------------:|------------:|------------------:|-----------:|-----------:|------------:|---------:|
| nf4 confidence |           10 |      -0.444 |            12.709 |     73.679 |      0.736 |       0.158 |     0.48 |
| nf4 confidence |           20 |      -0.7   |            19.064 |     73.612 |      0.669 |       0.114 |     0.52 |
| nf4 confidence |           30 |      -0.891 |            30.602 |     74.348 |      1.405 |       0.098 |     0.72 |
| learned        |           10 |       0.667 |            12.04  |     73.93  |      0.987 |       0.181 |     0.52 |
| learned        |           20 |       0.455 |            19.9   |     74.883 |      1.94  |       0.168 |     0.8  |
| learned        |           30 |       0.201 |            30.435 |     74.732 |      1.789 |       0.115 |     0.84 |

![Routing curve](routing_curve.png)

## Notes

- Capability labels partly come from dataset annotations (GQA question programs, VQAv2 answer types), so `question type` and the `meta` features assume the task type is known at inference. `first_word` and question length are the purely question-derived part.
- Ties in router scores (random, question type) are broken at random in expectation, so those curves have no sampling noise.
- Offline evaluation from saved runs. A live cascade keeps both models loaded, so peak memory is roughly the sum of the nf4 and 16bit peaks, unless 16bit is loaded on demand.