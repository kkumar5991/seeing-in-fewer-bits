# RQ1: capability-level effect of quantization

Configs: `configs/main.yaml`, `configs/main_qwen25vl7b.yaml`. All folds.

Delta = accuracy at 16bit minus accuracy at the low precision, in points: positive means quantization hurt. 95% CIs and p-values come from a paired bootstrap over images (5000 resamples), so questions on the same image move together. `p_holm` is Holm-adjusted across the capability rows of each model (both low precisions). `all` is weighted by the set's composition (TextVQA 40%, VQAv2 30%, GQA 30%), not a per-dataset average.

## Headline

| model         | low_precision   | dataset   | capability   |    n |   acc_16bit |   acc_low | delta [95% CI] (pts)   |   rel_drop_pct |   degraded |   improved |   answer_changed_pct |   p_boot |   p_holm |
|:--------------|:----------------|:----------|:-------------|-----:|------------:|----------:|:-----------------------|---------------:|-----------:|-----------:|---------------------:|---------:|---------:|
| Qwen2.5-VL-7B | int8            | all       | all          | 2984 |        76.8 |      76.8 | +0.0 [-0.5, +0.5]      |            0   |         39 |         40 |                  4.4 |    0.969 |      nan |
| Qwen2.5-VL-7B | nf4             | all       | all          | 2984 |        76.8 |      76.5 | +0.3 [-0.3, +1.0]      |            0.4 |         81 |         71 |                  8.8 |    0.36  |      nan |
| Qwen3-VL-8B   | int8            | all       | all          | 2984 |        76.1 |      75.8 | +0.3 [-0.2, +0.8]      |            0.4 |         60 |         40 |                  5.5 |    0.316 |      nan |
| Qwen3-VL-8B   | nf4             | all       | all          | 2984 |        76.1 |      75.2 | +0.9 [+0.1, +1.6]      |            1.2 |        117 |         84 |                 11   |    0.025 |      nan |

![Delta by capability](delta_by_capability.png)

## By dataset and capability

| model         | low_precision   | dataset   | capability         |    n |   acc_16bit |   acc_low | delta [95% CI] (pts)   |   rel_drop_pct |   degraded |   improved |   answer_changed_pct |   p_boot |   p_holm |
|:--------------|:----------------|:----------|:-------------------|-----:|------------:|----------:|:-----------------------|---------------:|-----------:|-----------:|---------------------:|---------:|---------:|
| Qwen2.5-VL-7B | int8            | gqa       | all                |  884 |        59.6 |      59.7 | -0.1 [-1.0, +0.8]      |           -0.2 |          8 |          9 |                  4.2 |    0.896 |  nan     |
| Qwen2.5-VL-7B | int8            | gqa       | spatial_relational |  300 |        49.7 |      50   | -0.3 [-2.3, +1.6]      |           -0.7 |          4 |          5 |                  7.7 |    0.88  |    1     |
| Qwen2.5-VL-7B | int8            | gqa       | attribute          |  300 |        68.3 |      68.3 | +0.0 [-1.3, +1.3]      |            0   |          2 |          2 |                  2   |    1     |    1     |
| Qwen2.5-VL-7B | int8            | gqa       | existence          |  100 |        81   |      80   | +1.0 [+0.0, +3.1]      |            1.2 |          1 |          0 |                  1   |    0.741 |    1     |
| Qwen2.5-VL-7B | int8            | gqa       | category           |  100 |        51   |      51   | +0.0 [-2.9, +2.9]      |            0   |          1 |          1 |                  3   |    1     |    1     |
| Qwen2.5-VL-7B | int8            | gqa       | scene              |   84 |        48.8 |      50   | -1.2 [-3.7, +0.0]      |           -2.4 |          0 |          1 |                  4.8 |    0.692 |    1     |
| Qwen2.5-VL-7B | int8            | vqav2     | all                |  900 |        82.3 |      82.8 | -0.4 [-1.2, +0.3]      |           -0.5 |         10 |         17 |                  4.1 |    0.267 |  nan     |
| Qwen2.5-VL-7B | int8            | vqav2     | yes_no             |  249 |        96.3 |      96.6 | -0.2 [-0.9, +0.2]      |           -0.3 |          2 |          2 |                  2.4 |    0.472 |    1     |
| Qwen2.5-VL-7B | int8            | vqav2     | counting           |  261 |        78.6 |      78.8 | -0.2 [-2.3, +1.8]      |           -0.3 |          5 |          6 |                  5.4 |    0.852 |    1     |
| Qwen2.5-VL-7B | int8            | vqav2     | other              |  390 |        75.8 |      76.6 | -0.7 [-1.9, +0.4]      |           -0.9 |          3 |          9 |                  4.4 |    0.215 |    1     |
| Qwen2.5-VL-7B | int8            | textvqa   | all                | 1200 |        85.4 |      85   | +0.5 [-0.3, +1.2]      |            0.5 |         21 |         14 |                  4.8 |    0.257 |  nan     |
| Qwen2.5-VL-7B | int8            | textvqa   | text_reading       | 1200 |        85.4 |      85   | +0.5 [-0.3, +1.2]      |            0.5 |         21 |         14 |                  4.8 |    0.257 |    1     |
| Qwen2.5-VL-7B | nf4             | gqa       | all                |  884 |        59.6 |      60.5 | -0.9 [-2.3, +0.3]      |           -1.5 |         13 |         21 |                  8.4 |    0.212 |  nan     |
| Qwen2.5-VL-7B | nf4             | gqa       | spatial_relational |  300 |        49.7 |      50.7 | -1.0 [-3.5, +1.6]      |           -2   |          6 |          9 |                 12.7 |    0.524 |    1     |
| Qwen2.5-VL-7B | nf4             | gqa       | attribute          |  300 |        68.3 |      67.7 | +0.7 [-1.0, +2.6]      |            1   |          5 |          3 |                  4.3 |    0.597 |    1     |
| Qwen2.5-VL-7B | nf4             | gqa       | existence          |  100 |        81   |      84   | -3.0 [-7.4, +1.0]      |           -3.7 |          1 |          4 |                  7   |    0.245 |    1     |
| Qwen2.5-VL-7B | nf4             | gqa       | category           |  100 |        51   |      54   | -3.0 [-7.5, +1.0]      |           -5.9 |          1 |          4 |                  9   |    0.233 |    1     |
| Qwen2.5-VL-7B | nf4             | gqa       | scene              |   84 |        48.8 |      50   | -1.2 [-3.8, +0.0]      |           -2.4 |          0 |          1 |                  8.3 |    0.74  |    1     |
| Qwen2.5-VL-7B | nf4             | vqav2     | all                |  900 |        82.3 |      82.5 | -0.2 [-1.3, +0.9]      |           -0.2 |         26 |         29 |                  9.7 |    0.754 |  nan     |
| Qwen2.5-VL-7B | nf4             | vqav2     | yes_no             |  249 |        96.3 |      95.8 | +0.6 [-1.1, +2.3]      |            0.6 |          6 |          4 |                  4.8 |    0.538 |    1     |
| Qwen2.5-VL-7B | nf4             | vqav2     | counting           |  261 |        78.6 |      79.3 | -0.8 [-3.0, +1.3]      |           -1   |          8 |          7 |                 10   |    0.482 |    1     |
| Qwen2.5-VL-7B | nf4             | vqav2     | other              |  390 |        75.8 |      76.1 | -0.3 [-2.0, +1.6]      |           -0.3 |         12 |         18 |                 12.6 |    0.79  |    1     |
| Qwen2.5-VL-7B | nf4             | textvqa   | all                | 1200 |        85.4 |      83.9 | +1.6 [+0.5, +2.6]      |            1.8 |         42 |         21 |                  8.4 |    0.002 |  nan     |
| Qwen2.5-VL-7B | nf4             | textvqa   | text_reading       | 1200 |        85.4 |      83.9 | +1.6 [+0.5, +2.6]      |            1.8 |         42 |         21 |                  8.4 |    0.002 |    0.043 |
| Qwen3-VL-8B   | int8            | gqa       | all                |  884 |        61.8 |      61.4 | +0.3 [-0.7, +1.4]      |            0.5 |         13 |         10 |                  5.5 |    0.596 |  nan     |
| Qwen3-VL-8B   | int8            | gqa       | spatial_relational |  300 |        50.3 |      49.7 | +0.7 [-1.1, +2.5]      |            1.3 |          5 |          3 |                  6.7 |    0.612 |    1     |
| Qwen3-VL-8B   | int8            | gqa       | attribute          |  300 |        71.3 |      71.7 | -0.3 [-1.7, +1.0]      |           -0.5 |          2 |          3 |                  3   |    0.856 |    1     |
| Qwen3-VL-8B   | int8            | gqa       | existence          |  100 |        87   |      85   | +2.0 [-1.9, +6.1]      |            2.3 |          3 |          1 |                  4   |    0.44  |    1     |
| Qwen3-VL-8B   | int8            | gqa       | category           |  100 |        49   |      49   | +0.0 [-4.0, +4.0]      |            0   |          2 |          2 |                  9   |    1     |    1     |
| Qwen3-VL-8B   | int8            | gqa       | scene              |   84 |        53.6 |      53.6 | +0.0 [-3.6, +3.5]      |            0   |          1 |          1 |                  8.3 |    1     |    1     |
| Qwen3-VL-8B   | int8            | vqav2     | all                |  900 |        80.9 |      80.7 | +0.2 [-0.6, +1.0]      |            0.3 |         20 |         13 |                  5.4 |    0.608 |  nan     |
| Qwen3-VL-8B   | int8            | vqav2     | yes_no             |  249 |        94.3 |      94.4 | -0.2 [-1.6, +1.3]      |           -0.2 |          4 |          5 |                  4.4 |    0.831 |    1     |
| Qwen3-VL-8B   | int8            | vqav2     | counting           |  261 |        77.2 |      76.5 | +0.7 [-1.3, +2.6]      |            0.9 |          9 |          4 |                  7.3 |    0.474 |    1     |
| Qwen3-VL-8B   | int8            | vqav2     | other              |  390 |        74.8 |      74.7 | +0.1 [-0.9, +1.1]      |            0.1 |          7 |          4 |                  4.9 |    0.828 |    1     |
| Qwen3-VL-8B   | int8            | textvqa   | all                | 1200 |        83   |      82.7 | +0.3 [-0.6, +1.1]      |            0.3 |         27 |         17 |                  5.5 |    0.504 |  nan     |
| Qwen3-VL-8B   | int8            | textvqa   | text_reading       | 1200 |        83   |      82.7 | +0.3 [-0.6, +1.1]      |            0.3 |         27 |         17 |                  5.5 |    0.504 |    1     |
| Qwen3-VL-8B   | nf4             | gqa       | all                |  884 |        61.8 |      60.1 | +1.7 [+0.2, +3.3]      |            2.7 |         31 |         16 |                 10   |    0.034 |  nan     |
| Qwen3-VL-8B   | nf4             | gqa       | spatial_relational |  300 |        50.3 |      50.3 | +0.0 [-2.7, +2.7]      |            0   |          8 |          8 |                 11   |    1     |    1     |
| Qwen3-VL-8B   | nf4             | gqa       | attribute          |  300 |        71.3 |      68   | +3.3 [+1.0, +5.8]      |            4.7 |         12 |          2 |                  6   |    0.006 |    0.108 |
| Qwen3-VL-8B   | nf4             | gqa       | existence          |  100 |        87   |      83   | +4.0 [+1.0, +8.3]      |            4.6 |          4 |          0 |                  4   |    0.03  |    0.51  |
| Qwen3-VL-8B   | nf4             | gqa       | category           |  100 |        49   |      49   | +0.0 [-6.1, +6.2]      |            0   |          5 |          5 |                 23   |    1     |    1     |
| Qwen3-VL-8B   | nf4             | gqa       | scene              |   84 |        53.6 |      52.4 | +1.2 [-2.5, +5.6]      |            2.2 |          2 |          1 |                 11.9 |    0.806 |    1     |
| Qwen3-VL-8B   | nf4             | vqav2     | all                |  900 |        80.9 |      80.5 | +0.4 [-0.6, +1.5]      |            0.5 |         37 |         28 |                 10.4 |    0.413 |  nan     |
| Qwen3-VL-8B   | nf4             | vqav2     | yes_no             |  249 |        94.3 |      93.8 | +0.4 [-1.1, +2.0]      |            0.5 |          6 |          4 |                  4.8 |    0.562 |    1     |
| Qwen3-VL-8B   | nf4             | vqav2     | counting           |  261 |        77.2 |      75.4 | +1.8 [-0.7, +4.3]      |            2.3 |         17 |          8 |                 12.3 |    0.153 |    1     |
| Qwen3-VL-8B   | nf4             | vqav2     | other              |  390 |        74.8 |      75.3 | -0.5 [-2.3, +1.1]      |           -0.7 |         14 |         16 |                 12.8 |    0.572 |    1     |
| Qwen3-VL-8B   | nf4             | textvqa   | all                | 1200 |        83   |      82.3 | +0.6 [-0.6, +1.9]      |            0.8 |         49 |         40 |                 12.2 |    0.322 |  nan     |
| Qwen3-VL-8B   | nf4             | textvqa   | text_reading       | 1200 |        83   |      82.3 | +0.6 [-0.6, +1.9]      |            0.8 |         49 |         40 |                 12.2 |    0.322 |    1     |

## Answer transitions vs 16bit

How many answers changed, and whether the change moved the score. Most changed answers can keep their score (for example a synonym that matches as many annotators).

| model         | low_precision   | dataset   | capability         |    n |   same_answer |   changed_same_score |   changed_worse |   changed_better |
|:--------------|:----------------|:----------|:-------------------|-----:|--------------:|---------------------:|----------------:|-----------------:|
| Qwen2.5-VL-7B | int8            | all       | all                | 2984 |          2853 |                   52 |              39 |               40 |
| Qwen2.5-VL-7B | int8            | gqa       | all                |  884 |           847 |                   20 |               8 |                9 |
| Qwen2.5-VL-7B | int8            | gqa       | spatial_relational |  300 |           277 |                   14 |               4 |                5 |
| Qwen2.5-VL-7B | int8            | gqa       | attribute          |  300 |           294 |                    2 |               2 |                2 |
| Qwen2.5-VL-7B | int8            | gqa       | existence          |  100 |            99 |                    0 |               1 |                0 |
| Qwen2.5-VL-7B | int8            | gqa       | category           |  100 |            97 |                    1 |               1 |                1 |
| Qwen2.5-VL-7B | int8            | gqa       | scene              |   84 |            80 |                    3 |               0 |                1 |
| Qwen2.5-VL-7B | int8            | vqav2     | all                |  900 |           863 |                   10 |              10 |               17 |
| Qwen2.5-VL-7B | int8            | vqav2     | yes_no             |  249 |           243 |                    2 |               2 |                2 |
| Qwen2.5-VL-7B | int8            | vqav2     | counting           |  261 |           247 |                    3 |               5 |                6 |
| Qwen2.5-VL-7B | int8            | vqav2     | other              |  390 |           373 |                    5 |               3 |                9 |
| Qwen2.5-VL-7B | int8            | textvqa   | all                | 1200 |          1143 |                   22 |              21 |               14 |
| Qwen2.5-VL-7B | int8            | textvqa   | text_reading       | 1200 |          1143 |                   22 |              21 |               14 |
| Qwen2.5-VL-7B | nf4             | all       | all                | 2984 |          2722 |                  110 |              81 |               71 |
| Qwen2.5-VL-7B | nf4             | gqa       | all                |  884 |           810 |                   40 |              13 |               21 |
| Qwen2.5-VL-7B | nf4             | gqa       | spatial_relational |  300 |           262 |                   23 |               6 |                9 |
| Qwen2.5-VL-7B | nf4             | gqa       | attribute          |  300 |           287 |                    5 |               5 |                3 |
| Qwen2.5-VL-7B | nf4             | gqa       | existence          |  100 |            93 |                    2 |               1 |                4 |
| Qwen2.5-VL-7B | nf4             | gqa       | category           |  100 |            91 |                    4 |               1 |                4 |
| Qwen2.5-VL-7B | nf4             | gqa       | scene              |   84 |            77 |                    6 |               0 |                1 |
| Qwen2.5-VL-7B | nf4             | vqav2     | all                |  900 |           813 |                   32 |              26 |               29 |
| Qwen2.5-VL-7B | nf4             | vqav2     | yes_no             |  249 |           237 |                    2 |               6 |                4 |
| Qwen2.5-VL-7B | nf4             | vqav2     | counting           |  261 |           235 |                   11 |               8 |                7 |
| Qwen2.5-VL-7B | nf4             | vqav2     | other              |  390 |           341 |                   19 |              12 |               18 |
| Qwen2.5-VL-7B | nf4             | textvqa   | all                | 1200 |          1099 |                   38 |              42 |               21 |
| Qwen2.5-VL-7B | nf4             | textvqa   | text_reading       | 1200 |          1099 |                   38 |              42 |               21 |
| Qwen3-VL-8B   | int8            | all       | all                | 2984 |          2820 |                   64 |              60 |               40 |
| Qwen3-VL-8B   | int8            | gqa       | all                |  884 |           835 |                   26 |              13 |               10 |
| Qwen3-VL-8B   | int8            | gqa       | spatial_relational |  300 |           280 |                   12 |               5 |                3 |
| Qwen3-VL-8B   | int8            | gqa       | attribute          |  300 |           291 |                    4 |               2 |                3 |
| Qwen3-VL-8B   | int8            | gqa       | existence          |  100 |            96 |                    0 |               3 |                1 |
| Qwen3-VL-8B   | int8            | gqa       | category           |  100 |            91 |                    5 |               2 |                2 |
| Qwen3-VL-8B   | int8            | gqa       | scene              |   84 |            77 |                    5 |               1 |                1 |
| Qwen3-VL-8B   | int8            | vqav2     | all                |  900 |           851 |                   16 |              20 |               13 |
| Qwen3-VL-8B   | int8            | vqav2     | yes_no             |  249 |           238 |                    2 |               4 |                5 |
| Qwen3-VL-8B   | int8            | vqav2     | counting           |  261 |           242 |                    6 |               9 |                4 |
| Qwen3-VL-8B   | int8            | vqav2     | other              |  390 |           371 |                    8 |               7 |                4 |
| Qwen3-VL-8B   | int8            | textvqa   | all                | 1200 |          1134 |                   22 |              27 |               17 |
| Qwen3-VL-8B   | int8            | textvqa   | text_reading       | 1200 |          1134 |                   22 |              27 |               17 |
| Qwen3-VL-8B   | nf4             | all       | all                | 2984 |          2656 |                  127 |             117 |               84 |
| Qwen3-VL-8B   | nf4             | gqa       | all                |  884 |           796 |                   41 |              31 |               16 |
| Qwen3-VL-8B   | nf4             | gqa       | spatial_relational |  300 |           267 |                   17 |               8 |                8 |
| Qwen3-VL-8B   | nf4             | gqa       | attribute          |  300 |           282 |                    4 |              12 |                2 |
| Qwen3-VL-8B   | nf4             | gqa       | existence          |  100 |            96 |                    0 |               4 |                0 |
| Qwen3-VL-8B   | nf4             | gqa       | category           |  100 |            77 |                   13 |               5 |                5 |
| Qwen3-VL-8B   | nf4             | gqa       | scene              |   84 |            74 |                    7 |               2 |                1 |
| Qwen3-VL-8B   | nf4             | vqav2     | all                |  900 |           806 |                   29 |              37 |               28 |
| Qwen3-VL-8B   | nf4             | vqav2     | yes_no             |  249 |           237 |                    2 |               6 |                4 |
| Qwen3-VL-8B   | nf4             | vqav2     | counting           |  261 |           229 |                    7 |              17 |                8 |
| Qwen3-VL-8B   | nf4             | vqav2     | other              |  390 |           340 |                   20 |              14 |               16 |
| Qwen3-VL-8B   | nf4             | textvqa   | all                | 1200 |          1054 |                   57 |              49 |               40 |
| Qwen3-VL-8B   | nf4             | textvqa   | text_reading       | 1200 |          1054 |                   57 |              49 |               40 |

## Sensitivity by 16bit confidence

Questions binned by the 16bit first-token margin (top-1 minus top-2 probability).

| model         | low_precision   | margin_16bit   |    n |   share_pct |   answer_changed_pct |   degraded_pct |   improved_pct |
|:--------------|:----------------|:---------------|-----:|------------:|---------------------:|---------------:|---------------:|
| Qwen3-VL-8B   | int8            | <0.3           |  215 |         7.2 |                 35.3 |           13.5 |            7   |
| Qwen3-VL-8B   | int8            | 0.3-0.7        |  320 |        10.7 |                 11.6 |            4.7 |            2.2 |
| Qwen3-VL-8B   | int8            | 0.7-0.95       |  427 |        14.3 |                  4   |            0.5 |            1.6 |
| Qwen3-VL-8B   | int8            | >=0.95         | 2022 |        67.8 |                  1.7 |            0.7 |            0.5 |
| Qwen3-VL-8B   | nf4             | <0.3           |  215 |         7.2 |                 46.5 |           16.7 |            9.3 |
| Qwen3-VL-8B   | nf4             | 0.3-0.7        |  320 |        10.7 |                 29.7 |           11.2 |            7.2 |
| Qwen3-VL-8B   | nf4             | 0.7-0.95       |  427 |        14.3 |                 12.6 |            3   |            3.5 |
| Qwen3-VL-8B   | nf4             | >=0.95         | 2022 |        67.8 |                  3.9 |            1.6 |            1.3 |
| Qwen2.5-VL-7B | int8            | <0.3           |  434 |        14.5 |                 21.2 |            6   |            6.5 |
| Qwen2.5-VL-7B | int8            | 0.3-0.7        |  502 |        16.8 |                  4.4 |            1.2 |            1.4 |
| Qwen2.5-VL-7B | int8            | 0.7-0.95       |  581 |        19.5 |                  1.9 |            0.3 |            0.7 |
| Qwen2.5-VL-7B | int8            | >=0.95         | 1467 |        49.2 |                  0.4 |            0.3 |            0.1 |
| Qwen2.5-VL-7B | nf4             | <0.3           |  434 |        14.5 |                 33.9 |            8.1 |            9.7 |
| Qwen2.5-VL-7B | nf4             | 0.3-0.7        |  502 |        16.8 |                 13.9 |            4.8 |            3.2 |
| Qwen2.5-VL-7B | nf4             | 0.7-0.95       |  581 |        19.5 |                  4.3 |            1.7 |            1.5 |
| Qwen2.5-VL-7B | nf4             | >=0.95         | 1467 |        49.2 |                  1.4 |            0.8 |            0.3 |

## Resources

| model         | precision   |   accuracy |   latency_mean_s |   latency_p50_s |   latency_p95_s |   input_tokens_mean |   footprint_GiB |   peak_mem_GiB |   load_time_s | gpu                   |   peak_mem_GiB_vs_16bit |   footprint_GiB_vs_16bit |   latency_vs_16bit |
|:--------------|:------------|-----------:|-----------------:|----------------:|----------------:|--------------------:|----------------:|---------------:|--------------:|:----------------------|------------------------:|-------------------------:|-------------------:|
| Qwen2.5-VL-7B | 16bit       |      0.768 |            0.22  |           0.174 |           0.381 |             628.088 |          15.445 |         15.674 |         6.348 | NVIDIA A100-SXM4-40GB |                   1     |                    1     |              1     |
| Qwen2.5-VL-7B | int8        |      0.768 |            0.668 |           0.599 |           1.149 |             628.088 |           8.74  |          9.278 |       121.463 | NVIDIA A100-SXM4-40GB |                   0.592 |                    0.566 |              3.029 |
| Qwen2.5-VL-7B | nf4         |      0.765 |            0.269 |           0.231 |           0.449 |             628.088 |           5.387 |          6.145 |        17.31  | NVIDIA A100-SXM4-40GB |                   0.392 |                    0.349 |              1.222 |
| Qwen3-VL-8B   | 16bit       |      0.761 |            0.2   |           0.179 |           0.37  |             494.007 |          16.33  |         16.653 |         6.612 | NVIDIA A100-SXM4-40GB |                   1     |                    1     |              1     |
| Qwen3-VL-8B   | int8        |      0.758 |            0.702 |           0.552 |           1.278 |             494.007 |           9.329 |          9.87  |       129.206 | NVIDIA A100-SXM4-40GB |                   0.593 |                    0.571 |              3.516 |
| Qwen3-VL-8B   | nf4         |      0.752 |            0.278 |           0.223 |           0.493 |             494.007 |           5.829 |          6.67  |        18.245 | NVIDIA A100-SXM4-40GB |                   0.401 |                    0.357 |              1.394 |
