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

# Boltz-2 weights + CCD (~6 GB), copied off $HOME.
#
# Two reasons this must not point at ~/.boltz. The obvious one is quota. The
# subtler one is a re-download loop: download_boltz2() tests `mols.tar` before
# `mols/`, so once the tarball is cleaned up after extraction it re-fetches the
# 1.8 GB CCD on every invocation -- which then fails on a full $HOME and takes
# the whole job with it. The group copy keeps an empty `mols.tar` as a sentinel
# so that check short-circuits.
export BOLTZ_CACHE="$AFFBENCH_CACHE/boltz"

# Never let anything spill into /tmp (forbidden on TSUBAME4) or $HOME.
export TMPDIR="${T4TMPDIR:-$AFFBENCH_CACHE/tmp}"

# Per-model interpreters. Each model has mutually incompatible deps, so they
# live in separate venvs and are invoked by absolute path.
# Boltz-2 runs from a dedicated env installed as boltz[cuda], not from the
# checkout's own .venv. That .venv lacks cuequivariance_torch, so Boltz-2 would
# fall back to non-kernel triangular attention while Boltzina and Nesso-1 both
# have cuEquivariance available -- which would bias the speed comparison against
# Boltz-2. Building a separate env also avoids mutating a checkout used
# elsewhere.
export BOLTZ_PY="$AFFBENCH_ROOT/envs/boltz2/bin/python"
export BOLTZ_BIN="$AFFBENCH_ROOT/envs/boltz2/bin/boltz"
export BOLTZINA_PY="/gs/bs/tga-ohuelab/sakano/git/boltzina_repos_v2/.venv/bin/python"
export BOLTZINA_BIN="/gs/bs/tga-ohuelab/sakano/git/boltzina_repos_v2/.venv/bin/boltzina"
export NESSO_PY="$AFFBENCH_ROOT/envs/nesso/bin/python"
export NESSO_BIN="$AFFBENCH_ROOT/envs/nesso/bin/nesso"
export AFFBENCH_PY="$AFFBENCH_ROOT/.venv/bin/python"

# Boltzina docks a pose, then converts the pose+receptor PDB to mmCIF with RCSB
# `maxit` before Boltz-2 scores it. maxit refuses to run without $RCSBROOT (it
# locates its CCD/dictionary data relative to it), and Boltzina's runtime_env()
# does not set it -- so every pose conversion fails with "Failed to create CIF
# file" and the shard scores 0/N ligands despite docking succeeding. Point it at
# the maxit install registered in ~/.boltzina/config.toml (its bin/ holds the
# maxit binary; RCSBROOT is that dir's parent).
export RCSBROOT="${RCSBROOT:-$HOME/.boltzina/maxit-v11.300-prod-src}"
