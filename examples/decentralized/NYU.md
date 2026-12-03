# Setting up a Globus Compute GPU endpoint on Empire AI (NYU)

This guide sets up a [Globus Compute](https://globus-compute.readthedocs.io) endpoint on the **Empire AI Alpha**
cluster ([support site](https://empireai.freshdesk.com/support/home)), so that a DAISY agent can send training jobs
(the CIFAR-10 example) to a GPU at NYU.

**How it works.** The endpoint is a small, long-running process on the Alpha **login node**. It needs no GPU itself.
When a task arrives, it submits a Slurm job that asks for **one GPU**. The job starts a worker, which runs the task in
the Python environment you build below and sends the result back. When the endpoint has been idle for a while, it
releases the job.

```text
agent (anywhere) --task--> Globus cloud --> endpoint on alpha1 --sbatch--> GPU node (worker runs APPFL code)
```

Nobody has tested these steps on Empire AI; they come from the Empire AI knowledge base and from our working setup on
ALCF Polaris. Each step says what it does and what to check, so you can fix things on your side. Places where you have
to make a choice, or where Empire AI may differ from what is written, are marked **Check:**. If you get stuck, send
the error and the log files listed under [Troubleshooting](#troubleshooting) to the APPFL team.

> **Use Alpha, not Beta.** Alpha (`alpha1.empireai.edu`) has x86 nodes with H100, H200 and RTX PRO 6000 GPUs. Beta and
> the Grace nodes are **ARM**: an environment built on Alpha does not run there, and the reverse. Build, run and test
> everything below on Alpha.

## Values you will fill in

| Placeholder | What it is | How to find it |
| --- | --- | --- |
| `<USER>` | Your Empire AI username | |
| `<ACCOUNT>` | Your Slurm account, of the form `<institution>_<pi_username>_<project_keyword>` | `sacctmgr show assoc user=$USER format=Account%20,QOS%60` |
| `<PROJECT_DIR>` | Your project directory, `/projects/ny/<pi_username>/<project_keyword>` | Matches your account name |
| `<BASE>` | A directory for this work, for example `<PROJECT_DIR>/<USER>/daisy` | |
| `<ENDPOINT_NAME>` | Any name for the endpoint, for example `empireai-gpu` | |

Put the environment and data in `<BASE>`. Your home directory (`/mnt/home/$USER`, 100 GB) also has room, but Empire
AI recommends it only for dotfiles and small configs. On Alpha, job I/O should use `/projects`, because `/ddn/scratch`
is not yet available on Alpha nodes.

**Check: SU cost.** GPU time is charged in service units (SU = GPUs × hours × the QoS factor), and so is `/projects`
storage. This setup asks for **one** GPU at a time. Ask your PI which account and QoS to charge.

---

## 1. Log in

```bash
ssh <USER>@alpha1.empireai.edu
```

You are asked for your password and a 6-digit authenticator code. You can set up an SSH key to skip the code (see
[How do I connect to Alpha/Beta?](https://empireai.freshdesk.com/support/solutions/articles/157000010767-how-do-i-connect-to-alpha-beta-)).
That article's SSH config example says `HostName alpha1.empire-ai.org`; the host its commands use is
`alpha1.empireai.edu`.

The endpoint runs on the login node where you start it, and you must be on that node to check, stop or restart it
later. **Check:** if `alpha1` turns out to be several machines behind one name, note the hostname (`hostname`) and
always return to that one.

Look up your account and QoS now; you need them in steps 4 and 5:

```bash
sacctmgr show assoc user=$USER format=Account%20,QOS%60
```

## 2. Build the Python environment

This step builds one environment that contains APPFL, PyTorch with CUDA, and the Globus Compute endpoint. The login
node uses it to run the endpoint, and the GPU job uses it to run the workers.

The Empire AI knowledge base documents no conda or Python module, so this guide installs **Miniforge** into your
project directory. (If `module avail` shows a conda, Miniforge or Python module, you can use that instead; the rest of
the guide stays the same.)

```bash
mkdir -p <BASE> && cd <BASE>

curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p <BASE>/miniforge     # -b: no prompts and no changes to ~/.bashrc
source <BASE>/miniforge/bin/activate

conda create -y -p <BASE>/env python=3.12
conda activate <BASE>/env
which python                                               # must print <BASE>/env/bin/python
```

- **Check:** `uname -m` must print `x86_64`. If it prints `aarch64`, you are on an ARM machine; log in to
  `alpha1.empireai.edu`.
- `python=3.12` matches the Python on the DAISY agent machines (Ubuntu 24.04). Another 3.x version works too, because
  the test below and APPFL send functions as source code, not bytecode.
- The environment is created by path (`-p`), so it can later be activated with its full path in the batch job.

**Install PyTorch with CUDA.** The login node has no GPU, so pip cannot detect which CUDA build you need. Choose it
explicitly:

```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

- **Use `cu128` or newer.** On Alpha, a job asking for one GPU (`--gres=gpu:1`) is routed to the **RTX PRO 6000
  Blackwell** nodes, and Blackwell GPUs need a PyTorch built for CUDA 12.8 or newer. Older builds fail on these GPUs
  with `sm_120 is not compatible`. `cu128` works on the H100 and H200 nodes too.
- **Check:** the driver on the GPU node must support the CUDA build. Step 4 prints it (`nvidia-smi`, top right).
- Install `torch` and `torchvision` together from the same URL. A `torchvision` built for a different `torch` fails at
  import with `operator torchvision::nms does not exist`.

**Install APPFL from source, and the endpoint:**

```bash
cd <BASE>
git clone https://github.com/APPFL/APPFL.git
cd APPFL
pip install -e ".[examples]"                         # editable, so a later `git pull` takes effect; [examples] adds the example dependencies
pip install "globus-compute-endpoint==4.20.0" "globus-compute-sdk==4.20.0"
```

- **Check:** the version must be **exactly** the one the agents use. A mismatch between the agent's SDK and the
  endpoint is a common cause of tasks failing to deserialize.
- If the APPFL team asks you to use a branch, add `git checkout <branch>` after `cd APPFL`.

**Verify the install** (all three should print without errors):

```bash
python -c "import appfl, torch, torchvision; print('appfl ok, torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
globus-compute-endpoint version
python -c "import globus_compute_sdk as g; print('sdk', g.__version__)"
```

## 3. Download the CIFAR-10 data (on the login node)

The worker reads CIFAR-10 from disk. Download it once now, from the login node, so the GPU job does not need internet
access. The Empire AI knowledge base does not say whether compute nodes can reach the internet.

```bash
mkdir -p <BASE>/data
OPENBLAS_NUM_THREADS=1 python -c "import torchvision; torchvision.datasets.CIFAR10('<BASE>/data', train=True, download=True)"
ls <BASE>/data                                       # cifar-10-batches-py/
```

`OPENBLAS_NUM_THREADS=1` avoids an OpenBLAS thread-creation error that some login nodes raise because of per-user
limits. It is harmless when it is not needed.

## 4. Check that a GPU job can use the environment

Before you involve Globus at all, take a short interactive GPU job and run PyTorch in it. If this step works, the
endpoint's GPU job will also work. If it fails, the error is much easier to read here than in the endpoint's logs.

```bash
srun --partition=alpha --qos=test --account=<ACCOUNT> --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=00:10:00 --pty bash

# now on the GPU node:
nvidia-smi                                           # GPU model, and "CUDA Version" = the newest CUDA the driver supports
export PATH=<BASE>/env/bin:$PATH                     # the same activation the endpoint's job will use
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
exit
```

- The last command should print `True` and a GPU name. If it prints `False` or warns that the GPU is not supported,
  reinstall PyTorch from step 2 with a CUDA build that matches `nvidia-smi`.
- **Check: partition.** As of September 2026, Alpha replaced per-institution partitions (such as `nyu`) with one
  partition, `alpha`, and **every job must give `--account`** (see
  [Job Submission and QoS Overview](https://empireai.freshdesk.com/support/solutions/articles/157000374474-empire-ai-alpha-job-submission-and-qos-overview)).
  Some older articles still show `-p nyu`. If Slurm rejects `alpha`, try the partition that your group's other job
  scripts use.
- **Check: QoS.** `test` (2 h maximum, half the SU rate) is meant for short checks like this one. The endpoint in step
  5 uses `standard` (48 h maximum). `burst` costs no SU but runs at the lowest priority and can be preempted, which
  would kill running tasks. Use the QoS names that `sacctmgr` listed for you.
- **Check: which GPU.** `--gres=gpu:1` gets an RTX PRO 6000 (96 GB), which is plenty for CIFAR-10. To ask for a
  specific type, use `--gres=gpu:nvidia_h100_80gb_hbm3:1` or `--gres=gpu:nvidia_h200:1`.
- Write down the exact flags that worked; step 5 uses the same ones.

## 5. Create and configure the endpoint

### 5a. Create it

```bash
export PATH=<BASE>/env/bin:$PATH
globus-compute-endpoint configure <ENDPOINT_NAME>
ls ~/.globus_compute/<ENDPOINT_NAME>/
```

This creates `~/.globus_compute/<ENDPOINT_NAME>/`, which contains `config.yaml` and `user_config_template.yaml.j2`.
Leave `config.yaml` as it is. The **template** describes how workers are started, and you replace it next.

> The default template builds a fresh `uv` Python environment for every task. That environment has neither APPFL nor
> PyTorch, so it must be replaced.

### 5b. Replace `user_config_template.yaml.j2`

Open `~/.globus_compute/<ENDPOINT_NAME>/user_config_template.yaml.j2`, delete everything in it, and paste the
following. Then replace each `<...>`.

```yaml
# Keep the endpoint up while it is idle between rounds (each heartbeat is about 30 s).
idle_heartbeats_soft: 240
idle_heartbeats_hard: 5760

engine:
  type: GlobusComputeEngine
  max_workers_per_node: 1          # one worker...
  available_accelerators: 1        # ...pinned to the one GPU the job asks for
  job_status_kwargs:
    max_idletime: 1800             # keep an idle GPU job 30 min, so the next round does not wait in the queue

  provider:
    type: SlurmProvider
    partition: alpha
    account: <ACCOUNT>             # required on Alpha
    qos: standard                  # or another QoS that sacctmgr lists for you
    exclusive: false               # ask for one GPU, not a whole 8-GPU node
    cores_per_node: 8              # becomes --cpus-per-task
    mem_per_node: 64               # GB
    scheduler_options: |
      #SBATCH --gres=gpu:1

    launcher:
      type: SrunLauncher

    worker_init: |
      export PATH=<BASE>/env/bin:$PATH
      export OPENBLAS_NUM_THREADS=1
      echo "worker host: $(hostname)"; which python; nvidia-smi -L

    walltime: "01:00:00"           # the GPU job's time limit; short so Slurm starts it quickly
    nodes_per_block: 1
    init_blocks: 0                 # start no job until a task arrives
    min_blocks: 0
    max_blocks: 1                  # at most one GPU job at a time
```

What each part does, and when you might change it:

- **`worker_init`** runs at the start of the GPU job, before the worker starts. Putting the environment's `bin` first
  on `PATH` activates it. Avoid `conda activate` here: in a batch job it often fails with
  `__conda_exe: command not found`. The `echo`/`which`/`nvidia-smi` line writes into the job's output file what
  actually ran, which makes failures easy to diagnose.
- **`partition`, `account`, `qos`** become `--partition`, `--account` and `--qos`. Use the values that worked in step
  4.
- **`scheduler_options`** is copied verbatim into the job script as `#SBATCH` lines. Put the GPU flag that worked in
  step 4 here.
- **`exclusive: false`** matters a lot here. Without it, Slurm reserves a whole node with 8 GPUs, and your account is
  charged for all of them.
- **`walltime`** is one hour, because short jobs usually start sooner. When a job ends, the endpoint submits a new
  one for the next task, so a longer experiment still runs, but it waits in the queue again each hour. A task that is
  still running when the job hits its limit fails. One CIFAR-10 evaluation takes a few minutes, so this is rare. If it
  happens, or if the queue is quick, raise the walltime (up to the QoS limit: 2 h for `test`, 48 h for `standard`).
  With a one-hour walltime, `qos: test` also fits, at half the SU rate.
- **`max_idletime`** keeps the GPU job alive for this many seconds after the last task. The job is charged while it
  idles, so this is a trade-off between a faster next round and SU cost. Lower it (for example to `300`) when you are
  not running an experiment.
- **`launcher: SrunLauncher`** starts the worker with `srun` inside the job. It is the standard choice for Slurm.
- **Workers connecting back.** The worker on the GPU node connects back to the endpoint on the login node over the
  cluster network. By default the endpoint advertises the login node's hostname. If the job starts but tasks never
  run (see [Troubleshooting](#troubleshooting)), add the following under `engine:`, with the name of the login node's
  interface that compute nodes can reach:

  ```yaml
    address:
      type: address_by_interface
      ifname: <IFACE>              # see `ip -4 addr` on the login node; usually the internal / InfiniBand one
  ```

## 6. Log in and start the endpoint

```bash
export PATH=<BASE>/env/bin:$PATH
globus-compute-endpoint login                        # log in to Globus Compute; prints a login link
globus-compute-endpoint start <ENDPOINT_NAME> --detach   # --detach: run in the background and return the prompt
```

- `globus-compute-endpoint login` prints a **Globus login link**. Open it in a browser. On the Globus login page,
  search for **New York University** in the organization box, log in with your NYU NetID, and paste the code back. The login is saved under `~/.globus_compute/`, so you
  log in once per machine; to switch identities, run `globus-compute-endpoint logout` first. The identity matters: by default
  **only the identity that owns the endpoint can send it tasks**; we will sort out who submits tasks
  when we set up the real run.
- `--detach` starts the endpoint as a background process, so it keeps running after you close the terminal or log
  out. Without it, the endpoint stays in the foreground and stops when your SSH session ends.

```bash
globus-compute-endpoint list                         # shows <ENDPOINT_NAME>, its UUID, and "Running"
```

Copy the **UUID**: it is the `endpoint_id` everyone will use.

Commands you will need later (run them on **the same login node**):

```bash
globus-compute-endpoint stop <ENDPOINT_NAME>
globus-compute-endpoint start <ENDPOINT_NAME> --detach   # start again after a stop, e.g. after `git pull` in APPFL
                                                     # (workers import APPFL once, so new code needs a stop + start)
squeue -u $USER                                      # the endpoint's GPU job, while one is up
```

**Check: login node policy.** The Empire AI knowledge base does not say whether long-running processes are allowed on
login nodes. The endpoint does no computation, but it keeps running. Confirm with Empire AI support
([open a ticket](https://empireai.freshdesk.com/support/tickets/new)) or your institutional representative.

## 7. Test the endpoint

Run this on the login node, in the same environment, with your UUID. It uses the login from step 6, so the task is
sent as the endpoint owner, which is what a single-user endpoint requires.

```bash
export PATH=<BASE>/env/bin:$PATH
cat > <BASE>/test_endpoint.py << 'EOF'
from globus_compute_sdk import Client, Executor
from globus_compute_sdk.serialize import CombinedCode


def add_func(a, b):
    return a + b


def gpu_info():
    import socket, torch, appfl
    return {
        "host": socket.gethostname(),
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "appfl": appfl.__file__,
    }


endpoint_id = "<YOUR_ENDPOINT_UUID>"
client = Client(code_serialization_strategy=CombinedCode())
with Executor(endpoint_id=endpoint_id, client=client) as gce:
    print(gce.submit(add_func, 5, 10).result())   # 15
    print(gce.submit(gpu_info).result())          # cuda: True, plus the GPU name
EOF
python <BASE>/test_endpoint.py
```

- **The first result can take a while.** The task waits until Slurm starts the GPU job (`squeue -u $USER` shows it as
  `PD`, then `R`). Later tasks run immediately while the job is up.
- `15` shows that the endpoint, Slurm and the worker all work. `gpu_info` shows that the task ran on a GPU node, in
  your environment, with APPFL importable. That is everything the CIFAR-10 example needs.
- `CombinedCode()` sends the function as source code, not bytecode, so it works even if the Python versions on the two
  sides differ. APPFL uses it too.
- **Testing from a different machine** (for example your laptop): install the same version there and **log in first**,
  with the same Globus identity that owns the endpoint (again choose **New York University** on the login page). Otherwise the task is rejected, or sent as someone else.

  ```bash
  pip install "globus-compute-sdk==4.20.0" "globus-compute-endpoint==4.20.0"   # the endpoint package provides `login`
  globus-compute-endpoint login
  python test_endpoint.py
  ```
- When you are done testing, run `scancel` on the endpoint's job (or lower `max_idletime`) so the idle GPU stops being
  charged.

### Troubleshooting

Where to look:

| File | What it tells you |
| --- | --- |
| `~/.globus_compute/<ENDPOINT_NAME>/endpoint.log` | The endpoint itself: login, tasks received, job submission |
| `~/.globus_compute/<ENDPOINT_NAME>/submit_scripts/*.submit` | The exact `sbatch` script that was generated from your template |
| `~/.globus_compute/<ENDPOINT_NAME>/submit_scripts/*.stdout`, `*.stderr` | Output of the GPU job, including the `worker_init` lines |
| `squeue -u $USER`, `sacct -u $USER -S today` | Whether the job is pending, running, or failed and why |

Empire AI's [Common QoS & scheduling errors](https://empireai.freshdesk.com/support/solutions/articles/157000376034-common-qos-scheduling-errors)
article explains the Slurm messages below in more detail.

| Symptom | Likely cause and fix |
| --- | --- |
| `Invalid account` | `account:` is missing or wrong. Use the value from `sacctmgr`. |
| `Invalid qos specification` | That QoS is not available to your account. Pick one `sacctmgr` lists. |
| `Invalid partition name` | See the partition note in step 4. |
| `Invalid generic resource (gres) specification` | Wrong GPU name in `--gres`. Use plain `gpu:1`, or a name from step 4. |
| `QOSMaxWallDurationPerJobLimit` | `walltime` is longer than the QoS allows. Shorten it. |
| `AssocGrpGRESMinutes` | Your account has used its GPU allocation. Ask your PI. |
| Job runs, but the test hangs and `.stdout` shows the worker started | The worker cannot reach the endpoint. Add the `address:` block from step 5b. |
| `.stderr` shows `python: command not found` or `No module named appfl` | `worker_init` does not activate the environment. Check the `PATH` line and that `<BASE>/env/bin/python` exists. |
| `.stderr` shows `EOFError` from multiprocessing, or the log says `Job is marked as MISSING` | Add `export TMPDIR=/tmp` to `worker_init`. This fixed the same error on Polaris. |
| `gpu_info` returns `cuda: False`, or a warning about `sm_120` | The PyTorch build is too old for the GPU or does not match the driver. Reinstall with `cu128` (step 2). |
| `Exec format error` or `cannot execute binary file` | The job landed on an ARM node. Stay on the `alpha` partition with x86 GPUs. |
| `AttributeError: ... GEN_EMAIL` when the endpoint starts | `pip install -U pyopenssl` |
| The test reports a deserialization or version error | The SDK and endpoint versions differ. Install `==4.20.0` for both. |

## 8. Let us know

Tell the APPFL team whether the test worked. If it did, send the endpoint UUID, and we will work with you to set up
the real distributed run. If something failed, send the error and the log files listed under
[Troubleshooting](#troubleshooting), and we will help you debug it.
