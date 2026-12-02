# Pilot summary: Qwen/Qwen2.5-VL-7B-Instruct

Config `configs/pilot.yaml`, outputs `outputs/pilot_qwen25vl7b`.

## Score by dataset

| dataset   |   16bit |   int8 |    nf4 |
|:----------|--------:|-------:|-------:|
| gqa       |  0.6471 | 0.6176 | 0.6471 |
| textvqa   |  0.8061 | 0.8152 | 0.8061 |
| vqav2     |  0.8848 | 0.8758 | 0.8545 |

## Score by capability

|                               |   16bit |   int8 |    nf4 |
|:------------------------------|--------:|-------:|-------:|
| ('gqa', 'attribute')          |  0.7647 | 0.7059 | 0.7647 |
| ('gqa', 'category')           |  0      | 0      | 0      |
| ('gqa', 'object')             |  1      | 1      | 1      |
| ('gqa', 'spatial_relational') |  0.5833 | 0.5833 | 0.5833 |
| ('textvqa', 'text_reading')   |  0.8061 | 0.8152 | 0.8061 |
| ('vqav2', 'counting')         |  0.72   | 0.72   | 0.72   |
| ('vqav2', 'other')            |  0.8647 | 0.8471 | 0.8059 |
| ('vqav2', 'yes_no')           |  0.9909 | 0.9909 | 0.9909 |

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
| int8            | gqa       |  34 |       0.0294 |     0      |      0.0882 |          1 |          0 |          33 |
| int8            | textvqa   |  33 |      -0.0091 |    -0.0273 |      0      |          0 |          1 |          32 |
| int8            | vqav2     |  33 |       0.0091 |    -0.0636 |      0.0909 |          1 |          1 |          31 |
| nf4             | gqa       |  34 |       0      |     0      |      0      |          0 |          0 |          34 |
| nf4             | textvqa   |  33 |       0      |     0      |      0      |          0 |          0 |          33 |
| nf4             | vqav2     |  33 |       0.0303 |     0      |      0.0909 |          1 |          0 |          32 |

## Resources

| precision   |   latency_mean_s |   latency_p50_s |   latency_p95_s |   input_tokens_mean |   footprint_GiB |   peak_mem_GiB |   load_time_s | gpu                   |
|:------------|-----------------:|----------------:|----------------:|--------------------:|----------------:|---------------:|--------------:|:----------------------|
| 16bit       |            0.205 |           0.171 |           0.37  |              592.05 |          15.445 |         15.674 |       104.385 | NVIDIA A100-SXM4-40GB |
| int8        |            0.686 |           0.559 |           1.145 |              592.05 |           8.74  |          9.244 |        18.233 | NVIDIA A100-SXM4-40GB |
| nf4         |            0.264 |           0.216 |           0.446 |              592.05 |           5.387 |          6.145 |        17.387 | NVIDIA A100-SXM4-40GB |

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
