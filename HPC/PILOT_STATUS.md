# OOD pilot verification (December 10, 2026, Eastern time)

Verified CUDA smoke PASS, exit 0, inside OOD allocation 70907 on b-19-178:

- Account: csci_ga_3033_91-2026fa
- Partition: c12m85-a100-1
- GPU: NVIDIA A100-SXM4-40GB, 40960 MiB
- Driver: 610.43.02
- Checks: CUDA allocation, device fill, synchronization, host readback.

This verifies CUDA infrastructure, not model inference. The bare Python had no
torch installation. The earlier standalone smoke job 69834 was cancelled.

Uploaded a git archive of commit 5803619 via OOD because the private GitHub clone
required authentication. SHA256 verified locally and remotely:
`f8cc90fd593d12933a50a036982d73a9b1106af7a57f4b8ece84269d324a3666`.
Remote source: `/scratch/sk13001/CVProject/seeing-in-fewer-bits`.

Verified setup and preparation:

| Job | Purpose | Result |
| --- | --- | --- |
| 70949 | CPU overlay creation, Miniforge/dependencies, repository tests | Completed, exit 0; 55 tests passed |
| 70950 | CPU pilot data and Qwen2.5-VL-7B download | Completed, exit 0; 100 manifest records |
| 70951 | One A100, five questions per precision | 16-bit completed; failed on malformed submitted precision `int8.` |
| 70977 | Resume with corrected `16bit int8 nf4` list | Finished December 9 at 23:35 Eastern; all three precisions complete |

All jobs explicitly use the account above. GPU pilots have a 30-minute limit.
Setup uses the shared image
`/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif` and personal overlay
`/scratch/sk13001/CVProject/cv_env/overlay-15GB-500K.ext3`.
Logs live under remote `HPC/logs/`; outputs use `configs/exp/ood_pilot.yaml`.

Environment: Python 3.14, torch 2.15.0+cu132, torchvision 0.29.2+cu132,
transformers 4.57.1, bitsandbytes 0.50.2. The original smoke allocation 70907
was released; monitoring uses a CPU OOD session.

Earlier setup submission 70928 had the wrong working directory and was
cancelled. Setup 70931 failed because the supplied SIF filename omitted `.0`;
dependent jobs 70932 and 70933 were cancelled. These are not successful runs.

## Verified artifacts

Downloaded through authenticated OOD Files and stored in
`outputs/exp_ood_pilot_qwen25vl7b/`. Each precision has five unique, paired
question IDs, nonempty predictions, finite numeric values, positive latency,
scores in [0, 1], and matching finite 5 x 3584 float32 feature arrays.
The final job log records successful summary generation. Slurm accounting independently confirms job 70977 COMPLETED, exit 0:0,
elapsed 00:03:56, under csci_ga_3033_91-2026fa. Job 70951 failed with exit 2:0
after 00:03:24 due to the malformed precision argument noted above.

| Precision | Inference peak GiB | Mean latency seconds |
| --- | ---: | ---: |
| 16bit | 15.542 | 0.154 |
| int8 | 9.004 | 0.552 |
| nf4 | 6.031 | 0.213 |

Audits confirm 162 vision and 196 language linear layers in the expected
Linear / Linear8bitLt / Linear4bit classes; the output head remains unquantized.
NF4 reports a slower-kernel fallback for an unaligned inner dimension of 3420.
These five GQA questions establish pipeline operation, not comparative accuracy
or representative speed. The 100-question manifest was prepared, but only five
questions per precision were executed.
