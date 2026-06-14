# gpu-occupier

A tiny CUDA "spinner" that parks **1 block / 1 thread on every visible GPU** and
holds the device(s) until you press **Ctrl+C** (clean, cooperative shutdown).

Pair it with **CUDA MPS** so the spinner shares the SMs *spatially* with other
processes instead of time-slicing the whole GPU (which otherwise ~halves the
throughput of anything running alongside it).

## Build

```bash
make                 # default ARCH=sm_80
make ARCH=sm_120     # match your GPU (RTX 50xx = sm_120); sm_70+ required for __nanosleep
```

## Run the spinner

```bash
./main               # occupies ALL visible GPUs
CUDA_VISIBLE_DEVICES=0,3 ./main   # restrict to specific GPUs
```
Press **Ctrl+C** to terminate the kernels cleanly (up to ~1s poll latency).

## Use MPS (spatial sharing)

Start the daemon once (no sudo needed for single-user):

```bash
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps-pipe
export CUDA_MPS_LOG_DIRECTORY=$HOME/.mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
```

**Every** process that should share must export the same two env vars before launch.

## Launch another program alongside the spinner

**Terminal A — spinner** (optionally cap its share of the SMs):
```bash
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps-pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps-log
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=5    # limit spinner to ~5% of SMs (optional)
./main
```

**Terminal B — your real workload:**
```bash
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps-pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps-log
python benchmark.py        # or any CUDA program
```

With MPS the spinner stays on ~1 SM and your workload keeps the rest; without
MPS the GPU time-slices between the two contexts and your workload slows ~2x.

## Stop MPS

```bash
echo quit | nvidia-cuda-mps-control
```

## Notes

- MPS works on any GPU with compute capability ≥ 3.5 (incl. consumer GeForce);
  single-user setups can stay in `Default` compute mode.
- `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` / `CUDA_MPS_PIPE_DIRECTORY` must be set in
  the client's environment **before** it starts.
