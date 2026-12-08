# Computer Vision Benchmarks (CV-Bench + MMVP) — Qwen/Qwen3-VL-8B-Instruct

GPU: `NVIDIA A100-SXM4-40GB`. Delta = acc_16bit - acc_low (positive = quantization hurt). 95% CIs: bootstrap over images (MMVP: over question pairs). `answer_changed_pct` compares option letters.

Rescored 12/8 with the fixed scorer in `scripts/exp/analyze_cv_vision.py` (letters A-F, text answers mapped to options, MMVP pairs by question index). The first version reported MMVP nf4 Delta = +6.0: 13 correct nf4 answers given as option text ("Yes" instead of "(a) Yes") were scored wrong.

| low   | dataset   | task               |   n |   acc_16bit_pct |   acc_low_pct |   delta_pts |   ci_low_pts |   ci_high_pts |   p_boot |   degraded |   improved |   answer_changed_pct |
|:------|:----------|:-------------------|----:|----------------:|--------------:|------------:|-------------:|--------------:|---------:|-----------:|-----------:|---------------------:|
| nf4   | all       | all                | 900 |           84.89 |         84.11 |        0.78 |        -0.66 |          2.21 |     0.31 |         26 |         19 |                 5.56 |
| nf4   | cv_bench  | all                | 600 |           86.17 |         86    |        0.17 |        -1.5  |          1.83 |     0.91 |         13 |         12 |                 5    |
| nf4   | cv_bench  | 2D:Count           | 181 |           70.17 |         70.17 |        0    |        -3.87 |          3.87 |     1    |          6 |          6 |                 9.39 |
| nf4   | cv_bench  | 2D:Relation        | 145 |           95.17 |         96.55 |       -1.38 |        -4.14 |          1.38 |     0.44 |          1 |          3 |                 2.76 |
| nf4   | cv_bench  | 3D:Depth           | 132 |           95.45 |         93.18 |        2.27 |        -1.52 |          6.06 |     0.35 |          5 |          2 |                 5.3  |
| nf4   | cv_bench  | 3D:Distance        | 142 |           88.73 |         88.73 |        0    |        -2.11 |          2.11 |     1    |          1 |          1 |                 1.41 |
| nf4   | mmvp      | all                | 300 |           82.33 |         80.33 |        2    |        -0.67 |          4.67 |     0.17 |         13 |          7 |                 6.67 |
| nf4   | mmvp      | visual_pattern     | 300 |           82.33 |         80.33 |        2    |        -0.67 |          4.67 |     0.17 |         13 |          7 |                 6.67 |
| nf4   | mmvp      | pairs (both right) | 150 |           67.33 |         62.67 |        4.67 |         0    |         10    |     0.08 |         11 |          4 |                 0    |
