# Shared environment for all model runs. Source this, do not execute it.
#
# $HOME on TSUBAME4 is quota-limited (and already near the limit), while model
# caches are large: Boltz-2 weights ~6 GB, Nesso-1 checkpoint + ESM-2 weights,
# and Triton's JIT kernel cache, which is written on every GPU process start.
# A single "Disk quota exceeded" from Triton kills an entire array task, so every
# cache is redirected onto the group filesystem here.

AFFBENCH_ROOT="${AFFBENCH_ROOT:-/gs/bs/tga-ohuelab/sakano/git/affinity-prediction-bench}"
AFFBENCH_CACHE="${AFFBENCH_CACHE:-/gs/bs/tga-ohuelab/sakano/cache/affbench}"

mkdir -p "$AFFBENCH_CACHE"/{triton,hf,torch,nesso,boltz,mpl,tmp}

# Triton JIT kernels (the one that actually blew up on $HOME).
export TRITON_CACHE_DIR="$AFFBENCH_CACHE/triton"
# HuggingFace: Nesso-1 checkpoint, CCD pickle, ESM-2 weights.
export HF_HOME="$AFFBENCH_CACHE/hf"
export HUGGINGFACE_HUB_CACHE="$AFFBENCH_CACHE/hf/hub"
export NESSO_CACHE="$AFFBENCH_CACHE/nesso"
# torch.hub / torch extensions.
export TORCH_HOME="$AFFBENCH_CACHE/torch"
export XDG_CACHE_HOME="$AFFBENCH_CACHE"
export MPLCONFIGDIR="$AFFBENCH_CACHE/mpl"

# Boltz-2 weights (~6 GB) already live in ~/.boltz; reuse them rather than
# re-downloading, but fall back to the group cache if that ever disappears.
if [ -f "$HOME/.boltz/boltz2_aff.ckpt" ]; then
    export BOLTZ_CACHE="$HOME/.boltz"
else
    export BOLTZ_CACHE="$AFFBENCH_CACHE/boltz"
fi

# Never let anything spill into /tmp (forbidden on TSUBAME4) or $HOME.
export TMPDIR="${T4TMPDIR:-$AFFBENCH_CACHE/tmp}"

# Per-model interpreters. Each model has mutually incompatible deps, so they
# live in separate venvs and are invoked by absolute path.
export BOLTZ_PY="/gs/bs/tga-ohuelab/sakano/git/boltz/.venv/bin/python"
export BOLTZ_BIN="/gs/bs/tga-ohuelab/sakano/git/boltz/.venv/bin/boltz"
export BOLTZINA_PY="/gs/bs/tga-ohuelab/sakano/git/boltzina_repos_v2/.venv/bin/python"
export BOLTZINA_BIN="/gs/bs/tga-ohuelab/sakano/git/boltzina_repos_v2/.venv/bin/boltzina"
export NESSO_PY="$AFFBENCH_ROOT/envs/nesso/bin/python"
export NESSO_BIN="$AFFBENCH_ROOT/envs/nesso/bin/nesso"
export AFFBENCH_PY="$AFFBENCH_ROOT/.venv/bin/python"
