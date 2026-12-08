# Computer Vision Benchmarks (CV-Bench + MMVP) — Qwen/Qwen3-VL-8B-Instruct

GPU: `NVIDIA A100-SXM4-40GB`. Delta = acc_16bit - acc_nf4 (positive = quantization hurt).

| dataset   | task           |   n |   acc_16bit_pct |   acc_nf4_pct |   delta_pts |   ci_low_pts |   ci_high_pts |   p_boot |   degraded |   improved |   answer_changed_pct |
|:----------|:---------------|----:|----------------:|--------------:|------------:|-------------:|--------------:|---------:|-----------:|-----------:|---------------------:|
| all       | all            | 900 |           83.33 |         81.56 |        1.78 |         0.11 |          3.43 |     0.04 |         35 |         19 |                29.44 |
| cv_bench  | all            | 600 |           84    |         84.33 |       -0.33 |        -1.83 |          1.33 |     0.76 |         11 |         13 |                39.17 |
| cv_bench  | 2D:Count       | 181 |           62.98 |         64.64 |       -1.66 |        -4.97 |          1.66 |     0.45 |          4 |          7 |                55.8  |
| cv_bench  | 2D:Relation    | 145 |           95.17 |         96.55 |       -1.38 |        -4.14 |          1.38 |     0.44 |          1 |          3 |                21.38 |
| cv_bench  | 3D:Depth       | 132 |           95.45 |         93.18 |        2.27 |        -1.52 |          6.06 |     0.35 |          5 |          2 |                15.15 |
| cv_bench  | 3D:Distance    | 142 |           88.73 |         88.73 |        0    |        -2.11 |          2.11 |     1    |          1 |          1 |                58.45 |
| mmvp      | all            | 300 |           82    |         76    |        6    |         2.33 |          9.67 |     0    |         24 |          6 |                10    |
| mmvp      | visual_pattern | 300 |           82    |         76    |        6    |         2.33 |          9.67 |     0    |         24 |          6 |                10    |
