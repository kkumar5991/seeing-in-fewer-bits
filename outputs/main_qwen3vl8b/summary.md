# Summary: Qwen/Qwen3-VL-8B-Instruct

Config `configs/main.yaml`, outputs `outputs/main_qwen3vl8b`.

## Score by dataset

| dataset   |   16bit |   int8 |    nf4 |
|:----------|--------:|-------:|-------:|
| gqa       |  0.6176 | 0.6143 | 0.6007 |
| textvqa   |  0.8297 | 0.827  | 0.8234 |
| vqav2     |  0.8091 | 0.807  | 0.8048 |

## Score by capability

|                               |   16bit |   int8 |    nf4 |
|:------------------------------|--------:|-------:|-------:|
| ('gqa', 'attribute')          |  0.7133 | 0.7167 | 0.68   |
| ('gqa', 'category')           |  0.49   | 0.49   | 0.49   |
| ('gqa', 'existence')          |  0.87   | 0.85   | 0.83   |
| ('gqa', 'scene')              |  0.5357 | 0.5357 | 0.5238 |
| ('gqa', 'spatial_relational') |  0.5033 | 0.4967 | 0.5033 |
| ('textvqa', 'text_reading')   |  0.8297 | 0.827  | 0.8234 |
| ('vqav2', 'counting')         |  0.7724 | 0.7651 | 0.7544 |
| ('vqav2', 'other')            |  0.7485 | 0.7474 | 0.7533 |
| ('vqav2', 'yes_no')           |  0.9426 | 0.9442 | 0.9382 |

## Questions per capability

|                               |    n |
|:------------------------------|-----:|
| ('gqa', 'attribute')          |  300 |
| ('gqa', 'category')           |  100 |
| ('gqa', 'existence')          |  100 |
| ('gqa', 'scene')              |   84 |
| ('gqa', 'spatial_relational') |  300 |
| ('textvqa', 'text_reading')   | 1200 |
| ('vqav2', 'counting')         |  261 |
| ('vqav2', 'other')            |  390 |
| ('vqav2', 'yes_no')           |  249 |

## Paired change vs 16bit (Delta = s_16bit - s_low; positive = quantization hurt)

95% CIs: bootstrap over images.

| low_precision   | dataset   |    n |   mean_delta |   ci95_low |   ci95_high |   degraded |   improved |   unchanged |   answer_changed |
|:----------------|:----------|-----:|-------------:|-----------:|------------:|-----------:|-----------:|------------:|-----------------:|
| int8            | gqa       |  884 |       0.0034 |    -0.0068 |      0.0143 |         13 |         10 |         861 |               49 |
| int8            | textvqa   | 1200 |       0.0027 |    -0.0057 |      0.0112 |         27 |         17 |        1156 |               66 |
| int8            | vqav2     |  900 |       0.0021 |    -0.006  |      0.0104 |         20 |         13 |         867 |               49 |
| nf4             | gqa       |  884 |       0.017  |     0.0022 |      0.0333 |         31 |         16 |         837 |               88 |
| nf4             | textvqa   | 1200 |       0.0063 |    -0.0062 |      0.0191 |         49 |         40 |        1111 |              146 |
| nf4             | vqav2     |  900 |       0.0043 |    -0.0064 |      0.0152 |         37 |         28 |         835 |               94 |

## Resources

| precision   |   accuracy |   latency_mean_s |   latency_p50_s |   latency_p95_s |   input_tokens_mean |   footprint_GiB |   peak_mem_GiB |   load_time_s | gpu                   |
|:------------|-----------:|-----------------:|----------------:|----------------:|--------------------:|----------------:|---------------:|--------------:|:----------------------|
| 16bit       |      0.761 |            0.2   |           0.179 |           0.37  |             494.007 |          16.33  |         16.653 |         6.612 | NVIDIA A100-SXM4-40GB |
| int8        |      0.758 |            0.702 |           0.552 |           1.278 |             494.007 |           9.329 |          9.87  |       129.206 | NVIDIA A100-SXM4-40GB |
| nf4         |      0.752 |            0.278 |           0.223 |           0.493 |             494.007 |           5.829 |          6.67  |        18.245 | NVIDIA A100-SXM4-40GB |

## Linear layers by component (16bit)

```
{
  "vision": {
    "Linear": 116
  },
  "language": {
    "Linear": 252
  },
  "lm_head": {
    "Linear": 1
  }
}
```

## Linear layers by component (int8)

```
{
  "vision": {
    "Linear8bitLt": 116
  },
  "language": {
    "Linear8bitLt": 252
  },
  "lm_head": {
    "Linear": 1
  }
}
```

## Linear layers by component (nf4)

```
{
  "vision": {
    "Linear4bit": 116
  },
  "language": {
    "Linear4bit": 252
  },
  "lm_head": {
    "Linear": 1
  }
}
```
