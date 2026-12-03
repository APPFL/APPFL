# Setting up a Globus Compute GPU endpoint on ISU Nova

This guide sets up a [Globus Compute](https://globus-compute.readthedocs.io) endpoint on Iowa State's
[Nova cluster](https://research.it.iastate.edu/nova), so that a DAISY agent can send training jobs (the CIFAR-10
example) to a GPU at ISU.

**How it works.** The endpoint is a small, long-running process on a Nova **login node**. It needs no GPU itself. When a
task arrives, it submits a Slurm job that asks for **one GPU**. The job starts a worker, which runs the task in the
Python environment you build below and sends the result back. When the endpoint has been idle for a while, it releases
the job.

```text
agent (anywhere) --task--> Globus cloud --> endpoint on a Nova login node --sbatch--> GPU node (worker runs APPFL code)
```

Nobody has tested these steps on Nova; they come from Nova's documentation and from our working setup on ALCF
Polaris. Each step says what it does and what to check, so you can fix things on your side. Places where you have
to make a choice, or where Nova may differ from what is written, are marked **Check:**. If you get stuck, send the
error and the log files from [Troubleshooting](#troubleshooting) to the APPFL team.

## Values you will fill in

| Placeholder | What it is | How to find it |
| --- | --- | --- |
| `<NETID>` | Your ISU NetID | |
| `<GROUP>` | Your Nova group, usually `its-hpc-nova-<PI NetID>` | `groups \| grep nova` |
| `<BASE>` | A directory for this project in group storage, for example `/work/<GROUP>/<NETID>/daisy` | `cdw` takes you to `/work/<GROUP>/<NETID>` |
| `<ACCOUNT>` | Your Slurm account (it may not be needed) | `sacctmgr show assoc user=$USER format=account,qos -p` |
| `<ENDPOINT_NAME>` | Any name for the endpoint, for example `nova-gpu` | |

Put everything in `<BASE>`, not in your home directory. Nova's home directory is limited to **10 GB**, and a PyTorch
environment alone uses about 6 GB.

---

## 1. Log in

You must be on the ISU network: on campus, on Eduroam, or on the ISU VPN.

```bash
ssh <NETID>@nova-login-1.its.iastate.edu
```

Log in to **one fixed login node** (`nova-login-1` or `nova-login-2`), not to `nova.its.iastate.edu`, which picks one
at random. The endpoint runs on the login node where you start it, and you must be on that same node to check, stop or
restart it later. Use the same node every time.

## 2. Build the Python environment

This step builds one environment that contains APPFL, PyTorch with CUDA, and the Globus Compute endpoint. The login
node uses it to run the endpoint, and the GPU job uses it to run the workers.

Nova has no conda module. It recommends **micromamba**
([FAQ](https://research.it.iastate.edu/faqs), [guide](https://research.it.iastate.edu/micromamba-usage-guide)).

```bash
mkdir -p <BASE> && cd <BASE>

module load micromamba
export MAMBA_ROOT_PREFIX=<BASE>/micromamba          # keeps packages out of the 10 GB home directory
eval "$(micromamba shell hook --shell=bash)"

micromamba create -y -p <BASE>/env python=3.12 -c conda-forge
micromamba activate <BASE>/env
which python                                         # must print <BASE>/env/bin/python
```

- **Check:** `python=3.12` matches the Python on the DAISY agent machines (Ubuntu 24.04). Another 3.x version works
  too, because the test below and APPFL send functions as source code, not bytecode. If micromamba is not available,
  `module spider python` lists Nova's Python modules, and `python -m venv <BASE>/env` on top of one of them works the
  same way.
- The environment is created by path (`-p`), not by name, so it can later be activated with its full path in the
  batch job.

**Install PyTorch with CUDA.** The login node has no GPU, so pip cannot detect which CUDA build you need. Choose it
explicitly:

```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

- **Check:** the CUDA build must be supported by the **driver on the GPU node** you will use. Step 4 prints the
  driver's CUDA version (`nvidia-smi`, top right). `cu128` needs a driver that supports CUDA 12.8 or newer. If the
  driver is older, reinstall with `cu126` or `cu124`. The RTX PRO 6000 (Blackwell) nodes need `cu128` or newer.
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
access. Nova's documentation does not say whether compute nodes can reach the internet.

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
salloc --partition=nova --nodes=1 --ntasks=1 --cpus-per-task=6 --mem=48G --gres=gpu:1 --time=00:30:00
#   add  --account=<ACCOUNT>  if Slurm asks for an account

# now on the GPU node:
nvidia-smi                                           # GPU model, and "CUDA Version" = the newest CUDA the driver supports
export PATH=<BASE>/env/bin:$PATH                     # the same activation the endpoint's job will use
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
exit
```

- The last command should print `True` and a GPU name. If it prints `False`, or warns that the GPU is not supported
  (`sm_XX is not compatible`), reinstall PyTorch from step 2 with a CUDA build that matches `nvidia-smi`.
- **Check: which GPU.** `--gres=gpu:1` gives you any available GPU. To ask for a specific type, use its Slurm name from
  the [Nova hardware page](https://research.it.iastate.edu/nova-hardware), for example `--gres=gpu:a100:1`,
  `--gres=gpu:l40s:1` or `--gres=gpu:h200:1`. Any of these is enough for CIFAR-10. Avoid `gh200`, which is an ARM node
  that this x86 environment cannot run on.
- Nova allows at most **6 CPU cores per GPU**. That is why `--cpus-per-task=6` is used here and in the endpoint
  config.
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
    max_idletime: 3600             # keep an idle GPU job up to 1 h, so the next round does not wait in the queue

  provider:
    type: SlurmProvider
    partition: nova
    account: <ACCOUNT>             # delete this line if your jobs do not need --account
    exclusive: false               # ask for one GPU, not a whole node
    cores_per_node: 6              # becomes --cpus-per-task; Nova allows at most 6 cores per GPU
    mem_per_node: 48               # GB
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
  on `PATH` activates it. Avoid `micromamba activate` here; shell activation hooks often fail in batch jobs. The
  `echo`/`which`/`nvidia-smi` line writes into the job's output file what actually ran, which makes failures easy to
  diagnose.
- **`scheduler_options`** is copied verbatim into the job script as `#SBATCH` lines. Put the same GPU flag that worked
  in step 4 here (for example `#SBATCH --gres=gpu:a100:1`). If your account needs a QoS, add `#SBATCH --qos=<QOS>` on
  its own line.
- **`exclusive: false`** matters. Without it, Slurm reserves a whole node, which waits longer and takes resources from
  other users.
- **`walltime`** is one hour, because short jobs usually start sooner. When a job ends, the endpoint submits a new
  one for the next task, so a longer experiment still runs, but it waits in the queue again each hour. A task that is
  still running when the job hits its limit fails. One CIFAR-10 evaluation takes a few minutes, so this is rare. If it
  happens, or if the queue is quick, raise the walltime.
- **`max_idletime`** keeps the GPU job alive for this many seconds after the last task. Higher values mean a faster
  next round, but the GPU stays reserved while idle. Lower it if this is a concern.
- **`launcher: SrunLauncher`** starts the worker with `srun` inside the job. It is the standard choice for Slurm.
- **Workers connecting back.** The worker on the GPU node connects back to the endpoint on the login node over the
  cluster network. By default the endpoint advertises the login node's hostname. If the job starts but tasks never
  run ([Troubleshooting](#troubleshooting)), add the following under `engine:`, with the name of the login node's interface
  that compute nodes can reach:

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
  search for **Iowa State University** in the organization box, log in with your ISU NetID, and paste the code back. The login is saved under `~/.globus_compute/`, so you
  log in once per machine; to switch identities, run `globus-compute-endpoint logout` first. The identity matters: by default
  **only the identity that owns the endpoint can send it tasks**; we will sort out who submits tasks when we set up the real run.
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
squeue --me                                          # the endpoint's GPU job, while one is up
```

**Check: login node policy.** Nova asks users not to run programs on login nodes. The endpoint does no computation,
but it is a process that keeps running. Ask Research IT (researchit@iastate.edu) whether this is acceptable, or whether
they prefer another host for it.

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

- **The first result can take a while.** The task waits until Slurm starts the GPU job (`squeue --me` shows it as
  `PD`, then `R`). Later tasks run immediately while the job is up.
- `15` shows that the endpoint, Slurm and the worker all work. `gpu_info` shows that the task ran on a GPU node, in
  your environment, with APPFL importable. That is everything the CIFAR-10 example needs.
- `CombinedCode()` sends the function as source code, not bytecode, so it works even if the Python versions on the two
  sides differ. APPFL uses it too.
- **Testing from a different machine** (for example your laptop): install the same version there and **log in first**,
  with the same Globus identity that owns the endpoint (again choose **Iowa State University** on the login page). Otherwise the task is rejected, or sent as someone else.

  ```bash
  pip install "globus-compute-sdk==4.20.0" "globus-compute-endpoint==4.20.0"   # the endpoint package provides `login`
  globus-compute-endpoint login
  python test_endpoint.py
  ```

### Troubleshooting

Where to look:

| File | What it tells you |
| --- | --- |
| `~/.globus_compute/<ENDPOINT_NAME>/endpoint.log` | The endpoint itself: login, tasks received, job submission |
| `~/.globus_compute/<ENDPOINT_NAME>/submit_scripts/*.submit` | The exact `sbatch` script that was generated from your template |
| `~/.globus_compute/<ENDPOINT_NAME>/submit_scripts/*.stdout`, `*.stderr` | Output of the GPU job, including the `worker_init` lines |
| `squeue --me`, `sacct -u $USER -S today` | Whether the job is pending, running, or failed and why |

| Symptom | Likely cause and fix |
| --- | --- |
| `sbatch: error: ... account` / `Invalid account or account/partition combination` | Set `account:` to your account from `sacctmgr`, or remove it if it is not needed. |
| `Invalid generic resource (gres) specification` | Wrong GPU name in `--gres`. Use a name from the Nova hardware page, or plain `gpu:1`. |
| Job stays `PD` for a long time | The queue is busy, or the request is too large. Try `--gres=gpu:1` without a type, a shorter `walltime`, or less `mem_per_node`. `squeue --me` shows the reason. |
| Job runs, but the test hangs and `.stdout` shows the worker started | The worker cannot reach the endpoint. Add the `address:` block from step 5b. |
| `.stderr` shows `python: command not found` or `No module named appfl` | `worker_init` does not activate the environment. Check the `PATH` line and that `<BASE>/env/bin/python` exists. |
| `.stderr` shows `EOFError` from multiprocessing, or the log says `Job is marked as MISSING` | Add `export TMPDIR=/tmp` to `worker_init`. This fixed the same error on Polaris. |
| `gpu_info` returns `cuda: False` | The CUDA build of PyTorch does not match the node's driver. Redo the PyTorch install from step 2 with the right `cuXXX`. |
| `AttributeError: ... GEN_EMAIL` when the endpoint starts | `pip install -U pyopenssl` |
| The test reports a deserialization or version error | The SDK and endpoint versions differ. Install `==4.20.0` for both. |
| `globus-compute-endpoint list` shows nothing or `Stopped` | You are on the other login node, or the endpoint exited. Check `endpoint.log`. |

## 8. Let us know

Tell the APPFL team whether the test worked. If it did, send the endpoint UUID, and we will work with you to set up
the real distributed run. If something failed, send the error and the log files listed under
[Troubleshooting](#troubleshooting), and we will help you debug it.
