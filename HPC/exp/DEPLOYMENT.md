# Cloud Bursting submission — December 10, 2026

Experiment source: `ee06f8f5efebd9110c96ca43a8ad47b0955dbaeb` on
`exp/a100-resolution-routing`, based on main `b4ca2c9`. The pilot branch was not merged.

Remote directory: `/scratch/sk13001/CVProject/seeing-resolution`.
Login: `sk13001`; account: `csci_ga_3033_91-2026fa`.
GPU partition: `c12m85-a100-1`, one A100 per task, at most two tasks concurrently.

| Stage | Slurm job | Dependency |
| --- | --- | --- |
| CPU data verification and model cache | 72323 | None |
| Eight stop/resume/no-op checks | 72324 | Preparation succeeds |
| 24 resolution × placement × model conditions | 72325 | All eight checks succeed |
| Resolution and net-gain routing analyses | 72326 | All 24 conditions succeed |

Submission was accepted; preparation was starting and the other stages were pending
dependencies at the initial queue check. These are submission records, not completed
experiment results. Check live state before resubmitting to avoid duplicate work.

The deployed checkpoint/configuration tests passed: **7 passed in 6.93 seconds**.
Local focused validation had 16 passes and 2 skips; synthetic end-to-end analysis also
passed. GPU restart checks remain a separate prerequisite enforced by Slurm.

The uploaded archive was from `2dd94ea`, followed by the exact `ee06f8f` environment
file update. Both remote SHA-256 values were verified:

- Archive: `a79f201f598e9b874793a9bf62afcdd78ae88c9fdfa124ebc5199c4368e40077`
- `HPC/exp/ood_env.sh`: `92bc6f4c667f530f4d490223523ddfde70666211906ca942e07f240bf47a6f93`

The existing personal pilot dataset is linked into the new directory; new main data
and outputs are isolated. Preparation must reproduce the canonical question/fold
fingerprint before any GPU job can start. Each completed inference is atomically
checkpointed to scratch; retries validate input/configuration identity and skip
completed questions. See [RESOLUTION_PLAN.md](RESOLUTION_PLAN.md) for retry limits,
budget, hypotheses, and analysis constraints.

From the remote experiment directory:

```bash
squeue -u sk13001
sacct -j 72323,72324,72325,72326 --format=JobID,State,ExitCode,Elapsed
tail -n 40 HPC/logs/res-prepare-72323.out
```
