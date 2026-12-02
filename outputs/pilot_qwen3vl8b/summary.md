# Pilot summary: Qwen/Qwen3-VL-8B-Instruct

Config `configs/pilot_qwen3vl8b.yaml`, outputs `outputs/pilot_qwen3vl8b`.

## Score by dataset

| dataset   |   16bit |   int8 |    nf4 |
|:----------|--------:|-------:|-------:|
| gqa       |  0.7353 | 0.7353 | 0.7353 |
| textvqa   |  0.8455 | 0.8455 | 0.7697 |
| vqav2     |  0.7606 | 0.8424 | 0.8394 |

## Score by capability

|                               |   16bit |   int8 |    nf4 |
|:------------------------------|--------:|-------:|-------:|
| ('gqa', 'attribute')          |  0.9412 | 0.8824 | 0.8824 |
| ('gqa', 'category')           |  0      | 0      | 0      |
| ('gqa', 'object')             |  1      | 1      | 1      |
| ('gqa', 'spatial_relational') |  0.5833 | 0.6667 | 0.6667 |
| ('textvqa', 'text_reading')   |  0.8455 | 0.8455 | 0.7697 |
| ('vqav2', 'counting')         |  0.52   | 0.72   | 0.72   |
| ('vqav2', 'other')            |  0.6882 | 0.7882 | 0.7824 |
| ('vqav2', 'yes_no')           |  0.9818 | 0.9818 | 0.9818 |

## Questions per capability

|                               |   n |
|:------------------------------|----:|
| ('gqa', 'attribute')          |  17 |
| ('gqa', 'category')           |   3 |
| ('gqa', 'object')             |   2 |
| ('gqa', 'spatial_relational') |  12 |
| ('textvqa', 'text_reading')   |  33 |
| ('vqav2', 'counting')         |   5 |
| ('vqav2', 'other')            |  17 |
| ('vqav2', 'yes_no')           |  11 |

## Paired change vs 16bit (Delta = s_16bit - s_low; positive = quantization hurt)

| low_precision   | dataset   |   n |   mean_delta |   ci95_low |   ci95_high |   degraded |   improved |   unchanged |
|:----------------|:----------|----:|-------------:|-----------:|------------:|-----------:|-----------:|------------:|
| int8            | gqa       |  34 |       0      |    -0.0882 |      0.0882 |          1 |          1 |          32 |
| int8            | textvqa   |  33 |       0      |     0      |      0      |          0 |          0 |          33 |
| int8            | vqav2     |  33 |      -0.0818 |    -0.1818 |      0      |          0 |          3 |          30 |
| nf4             | gqa       |  34 |       0      |    -0.0882 |      0.0882 |          1 |          1 |          32 |
| nf4             | textvqa   |  33 |       0.0758 |    -0.0092 |      0.1788 |          5 |          2 |          26 |
| nf4             | vqav2     |  33 |      -0.0788 |    -0.1758 |      0      |          0 |          3 |          30 |

## Resources

| precision   |   latency_mean_s |   latency_p50_s |   latency_p95_s |   input_tokens_mean |   footprint_GiB |   peak_mem_GiB |   load_time_s | gpu                   |
|:------------|-----------------:|----------------:|----------------:|--------------------:|----------------:|---------------:|--------------:|:----------------------|
| 16bit       |            0.188 |           0.137 |           0.341 |              463.57 |          16.33  |         16.648 |       106.328 | NVIDIA A100-SXM4-40GB |
| int8        |            0.713 |           0.571 |           1.205 |              463.57 |           9.329 |          9.852 |        18.769 | NVIDIA A100-SXM4-40GB |
| nf4         |            0.25  |           0.204 |           0.423 |              463.57 |           5.829 |          6.669 |        18.238 | NVIDIA A100-SXM4-40GB |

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
