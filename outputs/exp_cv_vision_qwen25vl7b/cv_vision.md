# Computer Vision Benchmarks (CV-Bench + MMVP) — Qwen/Qwen2.5-VL-7B-Instruct

GPU: `NVIDIA A100-SXM4-40GB`. Delta = acc_16bit - acc_low (positive = quantization hurt). 95% CIs: bootstrap over images (MMVP: over question pairs). `answer_changed_pct` compares option letters.

| low          | dataset   | task               |   n |   acc_16bit_pct |   acc_low_pct |   delta_pts |   ci_low_pts |   ci_high_pts |   p_boot |   degraded |   improved |   answer_changed_pct |
|:-------------|:----------|:-------------------|----:|----------------:|--------------:|------------:|-------------:|--------------:|---------:|-----------:|-----------:|---------------------:|
| nf4          | all       | all                | 900 |           79    |         75.56 |        3.44 |         1.68 |          5.13 |     0    |         47 |         16 |                 7.78 |
| nf4          | cv_bench  | all                | 600 |           79.67 |         76.33 |        3.33 |         1.33 |          5.33 |     0    |         30 |         10 |                 7.83 |
| nf4          | cv_bench  | 2D:Count           | 181 |           64.09 |         60.77 |        3.31 |         0.55 |          6.63 |     0.04 |          7 |          1 |                 8.29 |
| nf4          | cv_bench  | 2D:Relation        | 145 |           94.48 |         93.79 |        0.69 |        -2.07 |          3.45 |     0.82 |          3 |          2 |                 3.45 |
| nf4          | cv_bench  | 3D:Depth           | 132 |           87.88 |         81.06 |        6.82 |         2.27 |         12.12 |     0    |         10 |          1 |                 8.33 |
| nf4          | cv_bench  | 3D:Distance        | 142 |           76.76 |         73.94 |        2.82 |        -2.82 |          8.45 |     0.39 |         10 |          6 |                11.27 |
| nf4          | mmvp      | all                | 300 |           77.67 |         74    |        3.67 |         0.67 |          7    |     0.03 |         17 |          6 |                 7.67 |
| nf4          | mmvp      | visual_pattern     | 300 |           77.67 |         74    |        3.67 |         0.67 |          7    |     0.03 |         17 |          6 |                 7.67 |
| nf4          | mmvp      | pairs (both right) | 150 |           57.33 |         51.33 |        6    |         0    |         12    |     0.06 |         15 |          6 |                 0    |
| nf4_vision16 | all       | all                | 900 |           79    |         77    |        2    |         0.57 |          3.38 |     0    |         30 |         12 |                 5.11 |
| nf4_vision16 | cv_bench  | all                | 600 |           79.67 |         77.5  |        2.17 |         0.33 |          4    |     0.02 |         22 |          9 |                 5.83 |
| nf4_vision16 | cv_bench  | 2D:Count           | 181 |           64.09 |         62.98 |        1.1  |        -1.1  |          3.31 |     0.44 |          3 |          1 |                 4.42 |
| nf4_vision16 | cv_bench  | 2D:Relation        | 145 |           94.48 |         91.72 |        2.76 |         0.69 |          5.52 |     0.04 |          4 |          0 |                 2.76 |
| nf4_vision16 | cv_bench  | 3D:Depth           | 132 |           87.88 |         83.33 |        4.55 |         0    |          9.85 |     0.1  |          9 |          3 |                 9.09 |
| nf4_vision16 | cv_bench  | 3D:Distance        | 142 |           76.76 |         76.06 |        0.7  |        -4.23 |          4.93 |     0.91 |          6 |          5 |                 7.75 |
| nf4_vision16 | mmvp      | all                | 300 |           77.67 |         76    |        1.67 |        -0.33 |          4    |     0.16 |          8 |          3 |                 3.67 |
| nf4_vision16 | mmvp      | visual_pattern     | 300 |           77.67 |         76    |        1.67 |        -0.33 |          4    |     0.16 |          8 |          3 |                 3.67 |
| nf4_vision16 | mmvp      | pairs (both right) | 150 |           57.33 |         54    |        3.33 |        -0.67 |          7.33 |     0.12 |          7 |          2 |                 0    |
