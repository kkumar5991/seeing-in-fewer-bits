# RQ2: routing nf4 -> 16bit, Qwen2.5-VL-7B

Config `configs/main_qwen25vl7b.yaml`. Label: sensitive = s_16bit - s_nf4 > 0. Router inputs: nf4 answer confidence, final-token hidden state, question metadata. Fit on train, selected on val PR-AUC, reported on test.

## Folds

| fold   |    n |   sensitive |   improved |   acc_16bit |   acc_low |   sensitive_pct |
|:-------|-----:|------------:|-----------:|------------:|----------:|----------------:|
| test   |  598 |          16 |          8 |       0.751 |     0.74  |           2.676 |
| train  | 1790 |          53 |         47 |       0.77  |     0.767 |           2.961 |
| val    |  596 |          12 |         16 |       0.782 |     0.786 |           2.013 |

## Feature ablation (each row: best grid point on val)

Learned router = best val PR-AUC: **conf+meta / gbt**. Test base rate (PR-AUC of a random scorer): 0.027. `test_area_vs_oracle`: area between the policy's and random's routing curves over all budgets, as a fraction of the oracle's (1 = oracle, 0 = random).

| features         | model   | params                             |   val_pr_auc |   test_pr_auc |   test_roc_auc |   predict_ms_per_q |   test_area_vs_oracle |   test_acc@10% |   test_acc@20% |   test_acc@30% |
|:-----------------|:--------|:-----------------------------------|-------------:|--------------:|---------------:|-------------------:|----------------------:|---------------:|---------------:|---------------:|
| conf             | lr      | {'C': 10.0}                        |        0.083 |         0.088 |          0.818 |              0.006 |                 0.301 |         74.632 |         74.766 |         74.833 |
| conf             | gbt     | {'lr': 0.05, 'depth': 3}           |        0.145 |         0.126 |          0.811 |              0.008 |                 0.27  |         74.298 |         74.405 |         74.95  |
| meta             | lr      | {'C': 0.001}                       |        0.041 |         0.036 |          0.514 |              0.011 |                 0.076 |         74.385 |         74.515 |         74.465 |
| meta             | gbt     | {'lr': 0.05, 'depth': 2}           |        0.059 |         0.042 |          0.45  |              0.011 |                -0.08  |         74.314 |         74.307 |         74.214 |
| hidden           | lr      | {'C': 0.001, 'pca': 64}            |        0.141 |         0.049 |          0.648 |              0.083 |                 0.133 |         74.164 |         74.415 |         74.365 |
| hidden           | gbt     | {'lr': 0.1, 'depth': 2, 'pca': 16} |        0.146 |         0.055 |          0.641 |              0.097 |                 0.177 |         74.331 |         74.682 |         74.632 |
| conf+meta        | lr      | {'C': 10.0}                        |        0.066 |         0.084 |          0.802 |              0.012 |                 0.254 |         74.244 |         74.766 |         74.716 |
| conf+meta        | gbt     | {'lr': 0.1, 'depth': 3}            |        0.3   |         0.106 |          0.796 |              0.013 |                 0.279 |         74.214 |         74.716 |         74.716 |
| conf+meta+hidden | lr      | {'C': 0.001, 'pca': 64}            |        0.108 |         0.07  |          0.734 |              0.095 |                 0.185 |         74.231 |         74.716 |         74.933 |
| conf+meta+hidden | gbt     | {'lr': 0.1, 'depth': 2, 'pca': 64} |        0.152 |         0.168 |          0.838 |              0.134 |                 0.351 |         74.415 |         74.9   |         74.983 |

## Matched budgets (test)

always-nf4: 74.01, always-16bit: 75.12. Gain = accuracy minus always-nf4, in points, with a 95% CI from a bootstrap over images (2000 resamples). Latency: expected seconds per question for the cascade (nf4 for every question, plus 16bit for routed ones), router cost excluded (see `predict_ms_per_q`).

| policy         |   budget_pct |   accuracy |   gain_pts |   gain_ci_low |   gain_ci_high |   pct_of_oracle_gain |   precision |   recall |   latency_s_per_q |   area_vs_oracle |
|:---------------|-------------:|-----------:|-----------:|--------------:|---------------:|---------------------:|------------:|---------:|------------------:|-----------------:|
| random         |           10 |     74.124 |      0.11  |         0.01  |          0.223 |                6.408 |       0.027 |    0.1   |             0.289 |            0     |
| random         |           20 |     74.234 |      0.221 |         0.019 |          0.446 |               12.816 |       0.027 |    0.2   |             0.311 |            0     |
| random         |           30 |     74.344 |      0.331 |         0.029 |          0.668 |               19.223 |       0.027 |    0.3   |             0.332 |            0     |
| question type  |           10 |     74.126 |      0.113 |         0.009 |          0.241 |                6.532 |       0.021 |    0.078 |             0.299 |            0.022 |
| question type  |           20 |     74.238 |      0.225 |         0.018 |          0.481 |               13.063 |       0.021 |    0.156 |             0.33  |            0.022 |
| question type  |           30 |     74.351 |      0.338 |         0.027 |          0.722 |               19.595 |       0.021 |    0.234 |             0.361 |            0.022 |
| nf4 confidence |           10 |     74.398 |      0.385 |        -0.326 |          1.351 |               22.33  |       0.1   |    0.375 |             0.287 |            0.22  |
| nf4 confidence |           20 |     74.732 |      0.719 |        -0.136 |          1.664 |               41.748 |       0.092 |    0.688 |             0.306 |            0.22  |
| nf4 confidence |           30 |     74.783 |      0.769 |        -0.202 |          1.754 |               44.66  |       0.072 |    0.812 |             0.328 |            0.22  |
| learned        |           10 |     74.214 |      0.201 |        -0.39  |          0.917 |               11.65  |       0.1   |    0.375 |             0.291 |            0.279 |
| learned        |           20 |     74.716 |      0.702 |        -0.147 |          1.601 |               40.777 |       0.092 |    0.688 |             0.315 |            0.279 |
| learned        |           30 |     74.716 |      0.702 |        -0.101 |          1.707 |               40.777 |       0.061 |    0.688 |             0.339 |            0.279 |
| oracle         |           10 |     75.736 |      1.722 |         0.858 |          2.685 |              100     |       0.268 |    1     |             0.288 |            1     |
| oracle         |           20 |     75.736 |      1.722 |         0.858 |          2.685 |              100     |       0.134 |    1     |             0.31  |            1     |
| oracle         |           30 |     75.736 |      1.722 |         0.858 |          2.685 |              100     |       0.089 |    1     |             0.332 |            1     |

## Learned vs baselines (paired bootstrap, test)

| comparison               |   budget_pct |   diff_pts |   ci_low |   ci_high |   p_boot |
|:-------------------------|-------------:|-----------:|---------:|----------:|---------:|
| learned - random         |           10 |      0.09  |   -0.46  |     0.727 |    0.699 |
| learned - random         |           20 |      0.482 |   -0.213 |     1.218 |    0.184 |
| learned - random         |           30 |      0.371 |   -0.211 |     1.113 |    0.178 |
| learned - question type  |           10 |      0.088 |   -0.486 |     0.737 |    0.704 |
| learned - question type  |           20 |      0.477 |   -0.301 |     1.279 |    0.236 |
| learned - question type  |           30 |      0.365 |   -0.382 |     1.266 |    0.276 |
| learned - nf4 confidence |           10 |     -0.184 |   -1.091 |     0.543 |    0.603 |
| learned - nf4 confidence |           20 |     -0.017 |   -0.678 |     0.59  |    0.944 |
| learned - nf4 confidence |           30 |     -0.067 |   -0.651 |     0.673 |    0.904 |

## Deployed thresholds (set on val, applied to test)

| policy         |   target_pct |   threshold |   routed_test_pct |   accuracy |   gain_pts |   precision |   recall |
|:---------------|-------------:|------------:|------------------:|-----------:|-----------:|------------:|---------:|
| nf4 confidence |           10 |      -0.169 |            11.037 |     74.565 |      0.552 |       0.106 |    0.438 |
| nf4 confidence |           20 |      -0.399 |            21.739 |     74.732 |      0.719 |       0.085 |    0.688 |
| nf4 confidence |           30 |      -0.635 |            32.441 |     74.9   |      0.886 |       0.072 |    0.875 |
| learned        |           10 |       0.426 |             9.699 |     74.214 |      0.201 |       0.103 |    0.375 |
| learned        |           20 |       0.156 |            20.569 |     74.716 |      0.702 |       0.089 |    0.688 |
| learned        |           30 |       0.065 |            31.271 |     74.883 |      0.87  |       0.064 |    0.75  |

![Routing curve](routing_curve.png)

## Notes

- Capability labels partly come from dataset annotations (GQA question programs, VQAv2 answer types), so `question type` and the `meta` features assume the task type is known at inference. `first_word` and question length are the purely question-derived part.
- Ties in router scores (random, question type) are broken at random in expectation, so those curves have no sampling noise.
- Offline evaluation from saved runs. A live cascade keeps both models loaded, so peak memory is roughly the sum of the nf4 and 16bit peaks, unless 16bit is loaded on demand.