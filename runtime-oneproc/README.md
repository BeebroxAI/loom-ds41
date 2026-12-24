# DS41 one-process self-contained runtime bundle (2026-12-24)

Native serving runtime for **DeepSeek-V4.1-Flash-1214 EXL3 (`2.9 bpw`)** on **2× AMD Strix Halo (`gfx1151`)** linked by **Mellanox ConnectX RoCE v2**, packaged so each rank runs as **one native process per node** carrying its userspace RDMA drivers, HIP/ROCm runtime libraries, Loom/HIP kernel kit and Engram SSD I/O stack.

## What "one process per node" means

- Rank 0 (`bin/ds41-rank0` → `libexec/tensorfold-native`) is one native Zig process on Strix4: HTTP server, scheduler, tokenizer, KV/prefix cache, speculative proposer, Loom/HIP compute and RDMA collectives all inside that process.
- Rank 1 (`bin/ds41-rank1` → `libexec/tf-dsv41-lanes`) is one native Zig process on Strix3: lane worker, Loom/HIP compute, Engram I/O pool and RDMA collectives inside that process.
- The static 29 KB musl launchers only set `LD_LIBRARY_PATH`, `IBV_DRIVERS`, `ROCM_PATH` and rank-1 defaults, then call `execve(2)` on the engine ELF — the launcher is replaced by the engine in the same PID. No Python interpreter, no vLLM Python scheduler, no separate NCCL proxy process.
- TP=2 spans two physical nodes, so the pair is **two engine processes total** (one per node), communicating over RDMA.

## What is bundled vs. what stays in the kernel

| Component | How it is delivered | Verified |
|---|---|---|
| Engine ELF (`tensorfold-native`) | `libexec/` — promoted fail-fast build, SHA-256 `8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee` | Launches under `env -i` |
| Lane ELF (`tf-dsv41-lanes`) | `libexec/` — promoted fail-fast build, SHA-256 `02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872` | Launches under `env -i` |
| RDMA verbs + Mellanox `mlx5` provider | `lib/libibverbs.so.1`, `lib/libmlx5.so.1`, `lib/libmlx5-rdmav64.so` selected via `IBV_DRIVERS=<bundle>/lib/libmlx5` | `ibv_open_device` + `ibv_query_device` succeeded on ConnectX-5 (`rocep101s0`) under `env -i` with only `lib/` on `LD_LIBRARY_PATH` |
| RDMA transport / collectives | `loom-rdma` (`rdma_core.zig`, `rdma_nic.zig`, `rdma_proxy.zig`, `coll.hip`) compiled into the engine ELFs | Symbols present in binary (`rdma_proxy.RdmaProxy`, `rdma_nic.Nic`, `loom.gather_inline`) |
| HIP / ROCm userspace runtime | `lib/` holds 29 shared libraries incl. `libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libhipblas.so.3`, `libamd_comgr.so.3`, `libLLVM.so`, `libclang-cpp.so` and `librocm_sysdeps_*` | `ctypes.CDLL` loaded all three entry libraries from `lib/` only under `env -i` |
| Loom / HIP kernel kit | `share/hip/dsv41/` (14 MB: `manifest.json` + precompiled `objects/*.hsaco`); auto-passed as `--hip-kit` to rank 1 by `ds41-rank1` | Present in bundle; SHA256SUMS recorded |
| SSD / Engram I/O tweaks (in-process, no root) | Built into engine + enabled via `TF_DS_PROMPT_READS=protected`, `TF_DS_SCALE_WARM=1`, rank-1 `TF_DS_WEIGHT_CACHE=buffered` in config | Matches live production environment |
| SSD queue sysfs tweaks (optional) | `scripts/ssd-tweaks.sh` (`--print` non-root, `--apply` root-only for `scheduler=none` and `read_ahead_kb`) | `--print` tested |
| vLLM-compatible API | Served **in-process** by `tensorfold-native` (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, streaming, DSML tools). **vLLM's Python runtime is not embedded** — its serving role is replaced by the native Zig server. | `/health` and chat completions tested in production |

Only the Linux kernel interfaces and glibc loader remain on the host: `/dev/kfd`, `/dev/dri/*` (GPU), `/dev/infiniband/*` (RoCE NIC), kernel modules `amdgpu` and `mlx5_core`, and `libc`/`libm` (plus model weights, rank caches and external Engram NVMe tables, which are model data, not drivers).

## Use

Extract to a directory on each rank host and invoke the matching static launcher, passing the exact arguments normally given to `tensorfold-native` (rank 0) or `tf-dsv41-lanes` (rank 1):

```bash
tar -xzf ds41-oneproc-runtime-20261224.tar.gz
cd ds41-oneproc-runtime
sha256sum -c SHA256SUMS

# Rank 0 on head node (example — pass your production serve args):
./bin/ds41-rank0 serve /path/to/model --host 0.0.0.0 --port 18091 \
  --name dsv41-1214-loom-ab --context 524288 --parallel 4

# Rank 1 on worker node (normally launched by pair.sh with full lane args):
./bin/ds41-rank1 MODEL_DIR CACHE_DIR 1 2 MASTER_IP PORT KIT_DIR [lane flags...]
  # --hip-kit is automatically supplied from this bundle unless you pass it.

# Optional host NVMe queue settings (print is non-root; apply requires root):
./scripts/ssd-tweaks.sh --print
sudo ./scripts/ssd-tweaks.sh --apply   # DEV=nvme0n1 READAHEAD_KB=128
```

## Verification record (strix4, 2026-12-24, CPU-only — production model never stopped)

1. Static launchers verified `statically linked` (`file`), tested against dummy exec targets and then on real `libexec/` binaries with `env -i PATH=/usr/bin:/bin`: rank 0 emitted `usage: tensorfold-native ...`, rank 1 emitted `usage: tf-dsv41-lanes ...` (correct binary reached, no missing-library failure).
2. `ctypes.CDLL` under `env -i` with `LD_LIBRARY_PATH=<bundle>/lib` only loaded `libamdhip64.so.7`, `libhipblas.so.3` and `libibverbs.so.1` cleanly (all transitive ROCm/LLVM/Comgr/`rocm_sysdeps` libraries resolved inside `lib/`).
3. `IBV_DRIVERS=<bundle>/lib/libmlx5` under `env -i` loaded `lib/libmlx5-rdmav64.so` and opened ConnectX-5 via `ibv_get_device_list` / `ibv_open_device` / `ibv_query_device` (`rc=0`).
4. Engine ELF hashes match the production-promoted fail-fast binaries bit-for-bit.
