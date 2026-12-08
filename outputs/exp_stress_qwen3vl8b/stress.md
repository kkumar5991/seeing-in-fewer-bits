# Stress Benchmarks (ChartQA + HallusionBench) — Qwen/Qwen3-VL-8B-Instruct

GPU: `NVIDIA A100-SXM4-40GB`. Delta = acc_16bit - acc_nf4 (positive = quantization hurt).

| dataset   | capability   |   n |   acc_16bit_pct |   acc_nf4_pct |   delta_pts |   ci_low_pts |   ci_high_pts |   p_boot |   degraded |   improved |   answer_changed_pct |
|:----------|:-------------|----:|----------------:|--------------:|------------:|-------------:|--------------:|---------:|-----------:|-----------:|---------------------:|
| all       | all          | 741 |           76.65 |         76.25 |        0.4  |        -1.19 |          1.96 |     0.66 |         18 |         15 |                10.26 |
| chartqa   | all          | 500 |           85.8  |         85    |        0.8  |        -0.8  |          2.4  |     0.38 |         10 |          6 |                11.6  |
| chartqa   | 0            | 253 |           75.89 |         74.7  |        1.19 |        -1.58 |          3.95 |     0.49 |          8 |          5 |                17.39 |
| chartqa   | 1            | 247 |           95.95 |         95.55 |        0.4  |        -0.81 |          2.02 |     0.8  |          2 |          1 |                 5.67 |
| hallusion | all          | 241 |           57.68 |         58.09 |       -0.41 |        -3.98 |          3    |     0.92 |          8 |          9 |                 7.47 |
| hallusion | VD           | 138 |           53.62 |         52.9  |        0.72 |        -3.76 |          5.8  |     0.92 |          6 |          5 |                 7.97 |
| hallusion | VS           | 103 |           63.11 |         65.05 |       -1.94 |        -6.48 |          2.7  |     0.55 |          2 |          4 |                 6.8  |
