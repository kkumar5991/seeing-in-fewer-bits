# Summary: Qwen/Qwen2.5-VL-7B-Instruct

Config `configs/main_qwen25vl7b.yaml`, outputs `outputs/main_qwen25vl7b`.

## Score by dataset

| dataset   |   16bit |   int8 |    nf4 |
|:----------|--------:|-------:|-------:|
| gqa       |  0.5962 | 0.5973 | 0.6052 |
| textvqa   |  0.8544 | 0.8499 | 0.8388 |
| vqav2     |  0.8231 | 0.8276 | 0.8249 |

## Score by capability

|                               |   16bit |   int8 |    nf4 |
|:------------------------------|--------:|-------:|-------:|
| ('gqa', 'attribute')          |  0.6833 | 0.6833 | 0.6767 |
| ('gqa', 'category')           |  0.51   | 0.51   | 0.54   |
| ('gqa', 'existence')          |  0.81   | 0.8    | 0.84   |
| ('gqa', 'scene')              |  0.4881 | 0.5    | 0.5    |
| ('gqa', 'spatial_relational') |  0.4967 | 0.5    | 0.5067 |
| ('textvqa', 'text_reading')   |  0.8544 | 0.8499 | 0.8388 |
| ('vqav2', 'counting')         |  0.7858 | 0.7881 | 0.7935 |
| ('vqav2', 'other')            |  0.7585 | 0.7656 | 0.761  |
| ('vqav2', 'yes_no')           |  0.9635 | 0.9659 | 0.9578 |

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
| int8            | gqa       |  884 |      -0.0011 |    -0.0103 |      0.0079 |          8 |          9 |         867 |               37 |
| int8            | textvqa   | 1200 |       0.0045 |    -0.0032 |      0.0122 |         21 |         14 |        1165 |               57 |
| int8            | vqav2     |  900 |      -0.0044 |    -0.0124 |      0.0033 |         10 |         17 |         873 |               37 |
| nf4             | gqa       |  884 |      -0.009  |    -0.0227 |      0.0034 |         13 |         21 |         850 |               74 |
| nf4             | textvqa   | 1200 |       0.0157 |     0.0055 |      0.0259 |         42 |         21 |        1137 |              101 |
| nf4             | vqav2     |  900 |      -0.0018 |    -0.0129 |      0.009  |         26 |         29 |         845 |               87 |

## Resources

| precision   |   accuracy |   latency_mean_s |   latency_p50_s |   latency_p95_s |   input_tokens_mean |   footprint_GiB |   peak_mem_GiB |   load_time_s | gpu                   |
|:------------|-----------:|-----------------:|----------------:|----------------:|--------------------:|----------------:|---------------:|--------------:|:----------------------|
| 16bit       |      0.768 |            0.22  |           0.174 |           0.381 |             628.088 |          15.445 |         15.674 |         6.348 | NVIDIA A100-SXM4-40GB |
| int8        |      0.768 |            0.668 |           0.599 |           1.149 |             628.088 |           8.74  |          9.278 |       121.463 | NVIDIA A100-SXM4-40GB |
| nf4         |      0.765 |            0.269 |           0.231 |           0.449 |             628.088 |           5.387 |          6.145 |        17.31  | NVIDIA A100-SXM4-40GB |

## Linear layers by component (16bit)

```
{
  "vision": {
    "Linear": 162
  },
  "language": {
    "Linear": 196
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
    "Linear8bitLt": 162
  },
  "language": {
    "Linear8bitLt": 196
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
    "Linear4bit": 162
  },
  "language": {
    "Linear4bit": 196
  },
  "lm_head": {
    "Linear": 1
  }
}
```
