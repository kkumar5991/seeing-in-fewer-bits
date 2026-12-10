# OOD pilot status (December 9, 2026, Eastern time)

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

Submitted dependency chain (completion not yet verified):

| Job | Purpose |
| --- | --- |
| 70931 | CPU overlay creation, Miniforge/dependencies, repository tests |
| 70932 | CPU pilot data and Qwen2.5-VL-7B download, after successful 70931 |
| 70933 | One A100, five questions per precision, after successful 70932 |

All jobs explicitly use the account above. GPU pilot has a 30-minute limit.
Setup uses the shared image
`/share/apps/images/cuda13.0.1-cudnn9.13-ubuntu-24.04.3.sif` and personal overlay
`/scratch/sk13001/CVProject/cv_env/overlay-15GB-500K.ext3`.
Logs live under remote `HPC/logs/`; outputs use `configs/exp/ood_pilot.yaml`.
An initial setup submission 70928 had the wrong working directory and was
cancelled before resubmission as 70931.
