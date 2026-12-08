# Where the nf4 loss comes from

- Qwen3-VL-8B: 2944 shared questions; settings: nf4, nf4, vision at 16bit
- Qwen2.5-VL-7B: 2944 shared questions; settings: nf4, nf4, vision at 16bit

`delta_ci`: accuracy at 16bit minus the setting's, in points (positive = worse than 16bit). `recovered_ci`: setting minus all-4-bit nf4 (positive = keeping that component at 16bit helps). 95% CIs and p from a paired bootstrap over images.

![key rows](components_key.png)

| model         | dataset   | capability         | setting              |    n |   acc_16bit |   acc | delta_ci           | recovered_ci               |
|:--------------|:----------|:-------------------|:---------------------|-----:|------------:|------:|:-------------------|:---------------------------|
| Qwen3-VL-8B   | all       | all                | nf4                  | 2944 |        76.3 |  75.4 | +0.9 [+0.1, +1.7]  |                            |
| Qwen3-VL-8B   | all       | all                | nf4, vision at 16bit | 2944 |        76.3 |  76.4 | -0.1 [-0.7, +0.6]  | +1.0 [+0.3, +1.7] p=0.004  |
| Qwen3-VL-8B   | gqa       | all                | nf4                  |  884 |        61.8 |  60.1 | +1.7 [+0.1, +3.3]  |                            |
| Qwen3-VL-8B   | gqa       | all                | nf4, vision at 16bit |  884 |        61.8 |  62.4 | -0.7 [-2.0, +0.7]  | +2.4 [+1.2, +3.6] p=0.000  |
| Qwen3-VL-8B   | gqa       | spatial_relational | nf4                  |  300 |        50.3 |  50.3 | +0.0 [-2.6, +2.6]  |                            |
| Qwen3-VL-8B   | gqa       | spatial_relational | nf4, vision at 16bit |  300 |        50.3 |  51.3 | -1.0 [-3.1, +1.0]  | +1.0 [-0.7, +2.7] p=0.328  |
| Qwen3-VL-8B   | gqa       | attribute          | nf4                  |  300 |        71.3 |  68   | +3.3 [+1.0, +5.8]  |                            |
| Qwen3-VL-8B   | gqa       | attribute          | nf4, vision at 16bit |  300 |        71.3 |  71   | +0.3 [-2.0, +2.7]  | +3.0 [+1.3, +5.1] p=0.000  |
| Qwen3-VL-8B   | gqa       | existence          | nf4                  |  100 |        87   |  83   | +4.0 [+1.0, +8.2]  |                            |
| Qwen3-VL-8B   | gqa       | existence          | nf4, vision at 16bit |  100 |        87   |  85   | +2.0 [-2.0, +6.1]  | +2.0 [-2.0, +6.1] p=0.470  |
| Qwen3-VL-8B   | gqa       | category           | nf4                  |  100 |        49   |  49   | +0.0 [-6.1, +6.3]  |                            |
| Qwen3-VL-8B   | gqa       | category           | nf4, vision at 16bit |  100 |        49   |  56   | -7.0 [-12.8, -1.9] | +7.0 [+2.7, +12.2] p=0.002 |
| Qwen3-VL-8B   | gqa       | scene              | nf4                  |   84 |        53.6 |  52.4 | +1.2 [-2.4, +5.1]  |                            |
| Qwen3-VL-8B   | gqa       | scene              | nf4, vision at 16bit |   84 |        53.6 |  52.4 | +1.2 [+0.0, +3.7]  | +0.0 [-3.4, +3.6] p=1.000  |
| Qwen3-VL-8B   | vqav2     | all                | nf4                  |  860 |        81.9 |  81.4 | +0.5 [-0.6, +1.7]  |                            |
| Qwen3-VL-8B   | vqav2     | all                | nf4, vision at 16bit |  860 |        81.9 |  81.8 | +0.1 [-0.7, +1.0]  | +0.4 [-0.6, +1.4] p=0.413  |
| Qwen3-VL-8B   | vqav2     | yes_no             | nf4                  |  249 |        94.3 |  93.8 | +0.4 [-1.2, +2.0]  |                            |
| Qwen3-VL-8B   | vqav2     | yes_no             | nf4, vision at 16bit |  249 |        94.3 |  94.2 | +0.1 [-1.4, +1.5]  | +0.4 [-0.8, +1.6] p=0.558  |
| Qwen3-VL-8B   | vqav2     | counting           | nf4                  |  261 |        77.2 |  75.4 | +1.8 [-0.7, +4.4]  |                            |
| Qwen3-VL-8B   | vqav2     | counting           | nf4, vision at 16bit |  261 |        77.2 |  76.7 | +0.5 [-1.0, +2.2]  | +1.3 [-1.2, +3.8] p=0.334  |
| Qwen3-VL-8B   | vqav2     | other              | nf4                  |  350 |        76.7 |  77   | -0.3 [-2.3, +1.5]  |                            |
| Qwen3-VL-8B   | vqav2     | other              | nf4, vision at 16bit |  350 |        76.7 |  76.8 | -0.2 [-1.7, +1.2]  | -0.2 [-1.7, +1.3] p=0.806  |
| Qwen3-VL-8B   | textvqa   | all                | nf4                  | 1200 |        83   |  82.3 | +0.6 [-0.6, +1.9]  |                            |
| Qwen3-VL-8B   | textvqa   | all                | nf4, vision at 16bit | 1200 |        83   |  82.7 | +0.3 [-0.8, +1.3]  | +0.4 [-0.8, +1.5] p=0.546  |
| Qwen3-VL-8B   | textvqa   | text_reading       | nf4                  | 1200 |        83   |  82.3 | +0.6 [-0.6, +1.9]  |                            |
| Qwen3-VL-8B   | textvqa   | text_reading       | nf4, vision at 16bit | 1200 |        83   |  82.7 | +0.3 [-0.8, +1.3]  | +0.4 [-0.8, +1.5] p=0.546  |
| Qwen2.5-VL-7B | all       | all                | nf4                  | 2944 |        77.1 |  76.8 | +0.3 [-0.4, +1.0]  |                            |
| Qwen2.5-VL-7B | all       | all                | nf4, vision at 16bit | 2944 |        77.1 |  77.3 | -0.1 [-0.7, +0.4]  | +0.4 [-0.1, +0.9] p=0.085  |
| Qwen2.5-VL-7B | gqa       | all                | nf4                  |  884 |        59.6 |  60.5 | -0.9 [-2.2, +0.4]  |                            |
| Qwen2.5-VL-7B | gqa       | all                | nf4, vision at 16bit |  884 |        59.6 |  60.3 | -0.7 [-2.0, +0.7]  | -0.2 [-1.1, +0.6] p=0.708  |
| Qwen2.5-VL-7B | gqa       | spatial_relational | nf4                  |  300 |        49.7 |  50.7 | -1.0 [-3.5, +1.6]  |                            |
| Qwen2.5-VL-7B | gqa       | spatial_relational | nf4, vision at 16bit |  300 |        49.7 |  51.3 | -1.7 [-4.1, +0.7]  | +0.7 [-1.0, +2.3] p=0.564  |
| Qwen2.5-VL-7B | gqa       | attribute          | nf4                  |  300 |        68.3 |  67.7 | +0.7 [-1.0, +2.6]  |                            |
| Qwen2.5-VL-7B | gqa       | attribute          | nf4, vision at 16bit |  300 |        68.3 |  67.3 | +1.0 [-1.0, +3.0]  | -0.3 [-1.6, +0.7] p=0.770  |
| Qwen2.5-VL-7B | gqa       | existence          | nf4                  |  100 |        81   |  84   | -3.0 [-7.5, +1.0]  |                            |
| Qwen2.5-VL-7B | gqa       | existence          | nf4, vision at 16bit |  100 |        81   |  84   | -3.0 [-6.8, +0.0]  | +0.0 [-2.9, +3.0] p=1.000  |
| Qwen2.5-VL-7B | gqa       | category           | nf4                  |  100 |        51   |  54   | -3.0 [-7.4, +1.1]  |                            |
| Qwen2.5-VL-7B | gqa       | category           | nf4, vision at 16bit |  100 |        51   |  53   | -2.0 [-6.8, +3.1]  | -1.0 [-3.2, +0.0] p=0.742  |
| Qwen2.5-VL-7B | gqa       | scene              | nf4                  |   84 |        48.8 |  50   | -1.2 [-3.7, +0.0]  |                            |
| Qwen2.5-VL-7B | gqa       | scene              | nf4, vision at 16bit |   84 |        48.8 |  47.6 | +1.2 [-2.5, +4.9]  | -2.4 [-5.9, +0.0] p=0.271  |
| Qwen2.5-VL-7B | vqav2     | all                | nf4                  |  860 |        83.5 |  83.7 | -0.2 [-1.3, +0.9]  |                            |
| Qwen2.5-VL-7B | vqav2     | all                | nf4, vision at 16bit |  860 |        83.5 |  84   | -0.5 [-1.4, +0.4]  | +0.3 [-0.6, +1.2] p=0.558  |
| Qwen2.5-VL-7B | vqav2     | yes_no             | nf4                  |  249 |        96.3 |  95.8 | +0.6 [-1.1, +2.4]  |                            |
| Qwen2.5-VL-7B | vqav2     | yes_no             | nf4, vision at 16bit |  249 |        96.3 |  96.3 | +0.1 [-1.0, +1.2]  | +0.5 [-0.6, +1.9] p=0.481  |
| Qwen2.5-VL-7B | vqav2     | counting           | nf4                  |  261 |        78.6 |  79.3 | -0.8 [-3.0, +1.4]  |                            |
| Qwen2.5-VL-7B | vqav2     | counting           | nf4, vision at 16bit |  261 |        78.6 |  79.8 | -1.2 [-3.3, +0.8]  | +0.4 [-1.6, +2.5] p=0.682  |
| Qwen2.5-VL-7B | vqav2     | other              | nf4                  |  350 |        78.1 |  78.4 | -0.3 [-2.1, +1.4]  |                            |
| Qwen2.5-VL-7B | vqav2     | other              | nf4, vision at 16bit |  350 |        78.1 |  78.4 | -0.3 [-1.7, +1.0]  | +0.0 [-1.2, +1.1] p=1.000  |
| Qwen2.5-VL-7B | textvqa   | all                | nf4                  | 1200 |        85.4 |  83.9 | +1.6 [+0.5, +2.6]  |                            |
| Qwen2.5-VL-7B | textvqa   | all                | nf4, vision at 16bit | 1200 |        85.4 |  84.9 | +0.5 [-0.2, +1.4]  | +1.0 [+0.2, +1.9] p=0.019  |
| Qwen2.5-VL-7B | textvqa   | text_reading       | nf4                  | 1200 |        85.4 |  83.9 | +1.6 [+0.5, +2.6]  |                            |
| Qwen2.5-VL-7B | textvqa   | text_reading       | nf4, vision at 16bit | 1200 |        85.4 |  84.9 | +0.5 [-0.2, +1.4]  | +1.0 [+0.2, +1.9] p=0.019  |
