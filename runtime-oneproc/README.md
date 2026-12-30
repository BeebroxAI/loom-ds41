# DS41 one-process runtime bundle

The serving runtime for **DeepSeek-V4.1-Flash-1214 EXL3 (2.9 bpw)** on **two AMD Strix Halo machines (`gfx1151`)** linked by **Mellanox ConnectX RoCE v2**: engine, HIP/ROCm and RDMA libraries, and GPU kernels in one folder. `manifest.json` names the engine tag it was built from.

Each machine runs one native process. Rank 0 (`tensorfold-native`) is the HTTP server, scheduler and half of the model; rank 1 (`tf-dsv41-lanes`) is the other half. There is no Python serving process.

**Not included:** model weights, rank caches, Engram tables, adapters and the image encoder's weights. Prepare those with [`docs/INSTALLATION.md`](https://github.com/BeebroxAI/loom-ds41/blob/main/docs/INSTALLATION.md), sections 3 and 5.

## Use it with `pair.sh`

`pair.sh` starts both ranks with their full settings, so use it rather than starting the ranks by hand. Set up the deployment files first (installation guide, sections 6 and 7). Then, **on both machines**, extract the bundle to the same path under your home folder:

```bash
mkdir -p ~/ds41-bundle && tar -xzf ds41-oneproc-runtime-20261230.tar.gz -C ~/ds41-bundle
cd ~/ds41-bundle/ds41-oneproc-runtime && sha256sum -c --quiet SHA256SUMS && echo OK
```

On rank 0, name the bundle's `bin` folder relative to the home folder. For the service, add this line to the `[Service]` section of `dsv41-1214-loom-ab.service`, then run `systemctl --user daemon-reload` and restart it:

```ini
Environment=TF_DS_BIN_DIR=ds41-bundle/ds41-oneproc-runtime/bin
```

`pair.sh` compares only the launchers in `bin/` between the machines, not the engines behind them, so run the `sha256sum` check above on both.

Remove the line to go back to your own build. `pair.sh` still checks that ROCm is installed at `~/opt/rocm-10.0`, and still uses the kernel kit that `serve-1214.conf` names. The engine itself loads its libraries from the bundle; the verbs library also loads any RDMA providers installed on the host. We haven't tested a host without them.

## What is in it

| Folder | Contents |
|---|---|
| `bin/` | A small static launcher under four names: `ds41-rank0`, `ds41-rank1`, and the engine names `tensorfold-native` and `tf-dsv41-lanes` that `pair.sh` expects. It sets `LD_LIBRARY_PATH`, `IBV_DRIVERS`, `ROCM_PATH` and the kernel kit path, then replaces itself with the engine. |
| `libexec/` | The two engine binaries |
| `lib/` | HIP/ROCm, LLVM and RDMA verbs libraries with the `mlx5` provider |
| `lib/rocblas/`, `lib/hipblaslt/`, `.kpack/` | The BLAS libraries' GPU kernels for `gfx1151`. `.kpack` is a hidden folder; keep it when copying. |
| `share/hip/dsv41/` | The engine's kernel kit |
| `scripts/ssd-tweaks.sh` | Optional NVMe queue settings: `--print` needs no root, `--apply` does |
| `src/launcher.c` | The launcher's source |
| `licenses/` | Licences of the engine and the redistributed libraries |

The host provides the kernel drivers (`amdgpu`, `mlx5_core`), their device files, and glibc. The libraries come from Fedora 45 and need a glibc at least as new.

## Build it

`assemble_bundle.sh` builds the bundle from two engine binaries, a kernel kit and a ROCm 10.0 install. No GPU is needed:

```bash
VERSION=20261230 TAG=1214-18091-prod-encoder-20261230 \
  BIN=/path/to/native-hip/bin KIT=/path/to/hip/gfx1151/dsv41 OUT=/path/to/output \
  ./assemble_bundle.sh
```

`SHA256SUMS` and `manifest.json` here are copies of the files in the published bundle.

## The 24 December bundle

Don't use `ds41-oneproc-runtime-20261224.tar.gz`. It lacks the BLAS libraries' GPU kernels: in a GPU check on 30 December, rocBLAS aborted at its first matrix multiplication. The earlier checks had only loaded the libraries.
