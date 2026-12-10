# Summary: Qwen/Qwen2.5-VL-7B-Instruct

Config `configs/exp/ood_pilot.yaml`, outputs `outputs/exp_ood_pilot_qwen25vl7b`.

## Score by dataset

| dataset   |   16bit |   int8 |   nf4 |
|:----------|--------:|-------:|------:|
| gqa       |     0.6 |    0.4 |   0.6 |

## Score by capability

|                               |   16bit |   int8 |    nf4 |
|:------------------------------|--------:|-------:|-------:|
| ('gqa', 'attribute')          |  0.6667 | 0.3333 | 0.6667 |
| ('gqa', 'spatial_relational') |  0.5    | 0.5    | 0.5    |

## Questions per capability

|                               |   n |
|:------------------------------|----:|
| ('gqa', 'attribute')          |   3 |
| ('gqa', 'spatial_relational') |   2 |

## Paired change vs 16bit (Delta = s_16bit - s_low; positive = quantization hurt)

95% CIs: bootstrap over images.

| low_precision   | dataset   |   n |   mean_delta |   ci95_low |   ci95_high |   degraded |   improved |   unchanged |   answer_changed |
|:----------------|:----------|----:|-------------:|-----------:|------------:|-----------:|-----------:|------------:|-----------------:|
| int8            | gqa       |   5 |          0.2 |          0 |         0.6 |          1 |          0 |           4 |                1 |
| nf4             | gqa       |   5 |          0   |          0 |         0   |          0 |          0 |           5 |                1 |

## Resources

| precision   |   accuracy |   latency_mean_s |   latency_p50_s |   latency_p95_s |   input_tokens_mean |   footprint_GiB |   peak_mem_GiB |   load_time_s | gpu                   |
|:------------|-----------:|-----------------:|----------------:|----------------:|--------------------:|----------------:|---------------:|--------------:|:----------------------|
| 16bit       |        0.6 |            0.154 |           0.152 |           0.17  |               388.4 |          15.445 |         15.542 |       123.526 | NVIDIA A100-SXM4-40GB |
| int8        |        0.4 |            0.552 |           0.525 |           0.652 |               388.4 |           8.74  |          9.004 |       112.141 | NVIDIA A100-SXM4-40GB |
| nf4         |        0.6 |            0.213 |           0.198 |           0.239 |               388.4 |           5.387 |          6.031 |        16.921 | NVIDIA A100-SXM4-40GB |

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
