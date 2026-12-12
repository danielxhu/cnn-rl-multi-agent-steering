# HyPER C3 (Cirrostratus) quick start

Summarised from the Emory HyPER SharePoint user guide on 2026-12-11. Access was enabled on 2026-12-11. **Log in within 60 days, or the account is deactivated.**

## Log in

Connect to the Emory VPN first if you are off campus.

```bash
ssh dxhu2@cirrostratus.it.emory.edu
```

The first time you log in:

```bash
conda init bash
exit
```

Then log in again. Sessions time out after 15 minutes idle.

If you see "Remote host identification has changed", it is because there are two login nodes. Run this, then log in again:

```bash
ssh-keygen -R cirrostratus.it.emory.edu
```

VS Code Remote-SSH also works.

## Storage

| Path | Quota | Backup | Use for |
|---|---|---|---|
| `/users/dxhu2` | 50 GB | nightly | code, conda envs |
| `/scratch/dxhu2` | 1 TB | none | checkpoints, results, logs |
| `/group/<hai-netid>-g00` | 1 TB free (shared) | none | shared datasets |
| `/localscratch/$USER/$SLURM_JOB_ID` | ~6.8 TB per node | deleted at job end | fast temp I/O inside a job |

Copy files with rsync:

```bash
rsync -av policy/ dxhu2@cirrostratus.it.emory.edu:/users/dxhu2/research/policy/
```

## GPU partitions

| Partition | GPU | GPUs per node | Nodes | Account / cap |
|---|---|---|---|---|
| `b200-8-gm1432-c192-m2048` | B200 (179 GB) | 8 | 1, always on | `ai-gpu`: 1000 GPU-h running commitment per user |
| `rp6b-8-gm768-c192-m2048` | RTX Pro 6000 Blackwell (96 GB) | 8 | 1, always on | `ai-gpu`: 1000 GPU-h |
| `rp6b-1-gm96-c8-m64` | RTX Pro 6000 Blackwell | 1 | 2 | general |
| `l4-4-gm96-c96-m384` | L4 (24 GB) | 4 | 1 | general |

The general partitions share these caps: 4 GPUs at once, 300 GPU-h of running commitment, 256 CPUs at once and 30,000 CPU-h.

CPU partitions:

| Partition | Nodes | CPUs per node | Memory |
|---|---|---|---|
| `c64-m512` | 5 | 64 | 512 GB |
| `c128-m1024` | 2 | 128 | 1 TB |
| `c64-m512-priority-short` | 2 | 64 | 512 GB |

On `c64-m512-priority-short`, add `--qos=short12` to a job of 12 hours or less for a priority boost.

The hour caps count the **remaining walltime of running jobs**. They are not monthly quotas. A job whose own request exceeds a cap never starts. For example, 4 GPUs for 7 days is 672 GPU-h, which is over the 300 GPU-h cap.

## Job template

`--time` and `--mem` are required. GPU partitions also need `--gpus`.

```bash
#!/bin/bash
#SBATCH --job-name=frontier_eval
#SBATCH --partition=rp6b-1-gm96-c8-m64
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/dxhu2/logs/%x_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=daniel.hu2@emory.edu

source ~/.bashrc
conda activate research
cd /users/dxhu2/research
python policy/run_frontier.py --step eval
```

## Commands

| Command | What it does |
|---|---|
| `sbatch job.sh` | submit a job |
| `squeue --me` | show your jobs |
| `scancel <id>` | cancel a job |
| `sinfo` | show partition status |
| `srun -p rp6b-1-gm96-c8-m64 --gpus=1 --mem=16G --time=1:00:00 --pty bash` | interactive GPU shell |

Example scripts are at github.service.emory.edu/LITS/hyper-user-scripts. Help: hpc.help@emory.edu.
