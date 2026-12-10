# Component-level routing

Both fallbacks are cells those runs already recorded for every question: L16_V16 (full 16-bit) and L4_V16 (4-bit LM + 16-bit visual tokens). Routing score = minus the nf4 first-token margin (no training). Gain = routed accuracy minus nf4, in points, with a 95% CI (bootstrap over images). For CV-Bench/MMVP the margin also reflects answer format ("(b)" vs "b").

| model         | set       |    n | route to                 |   budget % |   gain (pts) |   ci low |   ci high |   oracle gain (pts) |
|:--------------|:----------|-----:|:-------------------------|-----------:|-------------:|---------:|----------:|--------------------:|
| Qwen2.5-VL-7B | cv_vision |  900 | full 16-bit              |         10 |         2.44 |     1.18 |      3.39 |                5.22 |
| Qwen2.5-VL-7B | cv_vision |  900 | full 16-bit              |         20 |         3.22 |     1.67 |      4.7  |                5.22 |
| Qwen2.5-VL-7B | cv_vision |  900 | full 16-bit              |         30 |         3.44 |     1.69 |      5.08 |                5.22 |
| Qwen2.5-VL-7B | cv_vision |  900 | full 16-bit              |        100 |         3.44 |     1.68 |      5.13 |                3.44 |
| Qwen2.5-VL-7B | cv_vision |  900 | 16-bit vision tower only |         10 |         0.78 |    -0.56 |      1.68 |                3.22 |
| Qwen2.5-VL-7B | cv_vision |  900 | 16-bit vision tower only |         20 |         1.44 |     0    |      2.77 |                3.22 |
| Qwen2.5-VL-7B | cv_vision |  900 | 16-bit vision tower only |         30 |         1.44 |     0    |      2.93 |                3.22 |
| Qwen2.5-VL-7B | cv_vision |  900 | 16-bit vision tower only |        100 |         1.44 |    -0.11 |      2.99 |                1.44 |
| Qwen3-VL-8B   | cv_vision |  900 | full 16-bit              |         10 |         0    |    -0.96 |      0.9  |                2.89 |
| Qwen3-VL-8B   | cv_vision |  900 | full 16-bit              |         20 |         0.44 |    -0.57 |      1.62 |                2.89 |
| Qwen3-VL-8B   | cv_vision |  900 | full 16-bit              |         30 |         0.89 |    -0.34 |      2.22 |                2.89 |
| Qwen3-VL-8B   | cv_vision |  900 | full 16-bit              |        100 |         0.78 |    -0.56 |      2.21 |                0.78 |
| Qwen3-VL-8B   | cv_vision |  900 | 16-bit vision tower only |         10 |         0.33 |    -0.33 |      1.01 |                1.33 |
| Qwen3-VL-8B   | cv_vision |  900 | 16-bit vision tower only |         20 |         0.44 |    -0.23 |      1.22 |                1.33 |
| Qwen3-VL-8B   | cv_vision |  900 | 16-bit vision tower only |         30 |         0.78 |    -0.11 |      1.57 |                1.33 |
| Qwen3-VL-8B   | cv_vision |  900 | 16-bit vision tower only |        100 |         0.44 |    -0.45 |      1.42 |                0.44 |
| Qwen2.5-VL-7B | main      | 1784 | full 16-bit              |         10 |        -0.19 |    -0.7  |      0.46 |                1.61 |
| Qwen2.5-VL-7B | main      | 1784 | full 16-bit              |         20 |        -0.33 |    -1.02 |      0.43 |                1.61 |
| Qwen2.5-VL-7B | main      | 1784 | full 16-bit              |         30 |        -0.36 |    -1.12 |      0.46 |                1.61 |
| Qwen2.5-VL-7B | main      | 1784 | full 16-bit              |        100 |        -0.54 |    -1.38 |      0.34 |               -0.54 |
| Qwen2.5-VL-7B | main      | 1784 | 16-bit vision tower only |         10 |        -0.23 |    -0.74 |      0.24 |                0.9  |
| Qwen2.5-VL-7B | main      | 1784 | 16-bit vision tower only |         20 |        -0.1  |    -0.63 |      0.41 |                0.9  |
| Qwen2.5-VL-7B | main      | 1784 | 16-bit vision tower only |         30 |        -0.13 |    -0.71 |      0.46 |                0.9  |
| Qwen2.5-VL-7B | main      | 1784 | 16-bit vision tower only |        100 |        -0.11 |    -0.7  |      0.47 |               -0.11 |
| Qwen3-VL-8B   | main      | 2984 | full 16-bit              |         10 |         0.35 |    -0.09 |      0.81 |                2.96 |
| Qwen3-VL-8B   | main      | 2984 | full 16-bit              |         20 |         0.73 |     0.16 |      1.32 |                2.96 |
| Qwen3-VL-8B   | main      | 2984 | full 16-bit              |         30 |         0.97 |     0.35 |      1.61 |                2.96 |
| Qwen3-VL-8B   | main      | 2984 | full 16-bit              |        100 |         0.88 |     0.1  |      1.64 |                0.88 |
| Qwen3-VL-8B   | main      | 2984 | 16-bit vision tower only |         10 |         0.35 |    -0.07 |      0.76 |                2.36 |
| Qwen3-VL-8B   | main      | 2984 | 16-bit vision tower only |         20 |         0.69 |     0.17 |      1.18 |                2.36 |
| Qwen3-VL-8B   | main      | 2984 | 16-bit vision tower only |         30 |         0.89 |     0.38 |      1.5  |                2.36 |
| Qwen3-VL-8B   | main      | 2984 | 16-bit vision tower only |        100 |         0.93 |     0.27 |      1.65 |                0.93 |
