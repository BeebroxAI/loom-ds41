# Installation and Configuration — DeepSeek-V4.1-Flash-1214 on 2× Strix Halo

This guide documents the exact stack running in production today on the Strix pair (verified 2026-12-24; engine, launcher and unit updated 2026-12-30). Every path, hash pin, environment variable, command-line flag and upstream download source below was read from the live production processes and upstream manifests, not inferred.

- **Current production deployment:** unit `dsv41-1214-loom-ab.service`, HTTP on `192.168.88.240:18091` (bind host is set by `SERVE_HOST` in `serve-1214.conf`).
- **Engine source (this repo):** branch `agent/ds41-18091-fp8-20261225`, code tag **`1214-18091-prod-encoder-20261230`**.
- **Live deployment scripts:** `deploy/1214-18091-production/` in `main` — byte-identical to the running deployment (SHA-256s listed in section 9).
- **Production engine binaries:**
  - `tensorfold-native` SHA-256 `29316e4868cee9e4fcbbb28828f65e2458a962c207abb008612593abf602c3a9`
  - `tf-dsv41-lanes` SHA-256 `680d287fcc2718995c98e15192189973290645150284d755be05c65542168682`
- **Prebuilt bundle:** `ds41-oneproc-runtime-20261230.tar.gz` contains these same two binaries (Path A). Don't use the 24 December bundle.

---

## 1. Hardware and interconnect

| Item | Node 0 (`strix4`, rank 0 — API + scheduler) | Node 1 (`strix3`, rank 1 — worker) |
|---|---|---|
| CPU / GPU | AMD Ryzen AI Max+ 395, Radeon 8060S **`gfx1151`**, 128 GiB unified memory (HIP reports ~124 GiB) | Identical |
| RDMA NIC | Mellanox **ConnectX-5**, verbs device **`rocep101s0`**, netdev **`enp101s0np0`** | Same (`rocep101s0` / `enp101s0np0`) |
| NIC link layer | PCIe-attached (`enp101s0np0`), 100 GbE-class fabric | Same |
| Direct-link IPv4 | **`10.10.10.104/24`** on `enp101s0np0` | **`10.10.10.103/24`** on `enp101s0np0` |
| Network MTU | `ip link` MTU **9000**; verbs active MTU **4096** | Same |
| RoCE v2 GID | Index **5** — IPv4-mapped `::ffff:10.10.10.104` (`gid_attrs/types/5` = `RoCE v2`) | RoCE v2 IPv4 GID for `10.10.10.103` |
| TP master | `10.10.10.104`, port **`29743`** (`TF_TP_PORT=29743`, `TF_TP_WORLD=2`) | Connects out to `10.10.10.104:29743` |
| Measured RDMA band | 64 B latency **2.66 µs**, ~**93.7 Gb/s** duplex throughput on RoCE v2 | — |
| Storage | NVMe SSD (**Kingston OM8TAP42048K1-A00**, 1.9 TB) holding checkpoint, Engram tables, rank cache and bundle | Local NVMe SSD holding Engram tables, rank 1 cache and bundle |
| Filesystem | Btrfs `/home` mounted `rw,relatime,seclabel,compress=zstd:1,ssd,discard=async,space_cache=v2` | Same |
| OS kernel | `7.3.8-300.fc45.x86_64` | `7.3.8-300.fc45.x86_64` |

**RDMA layout notes (important):**
- The engine's TP control/master link and the RDMA slot collective (`TF_COLL_KIND=rdma`, `TF_COLL_STAGING=dma`) run over the ConnectX-5 link. `TP_STRIPE` and `COLL_PROXY_STRIPE_KIB` **must be empty/0** for `TRANSPORT=rdma`.
- `pair.sh` SSHes from rank 0 to rank 1 using the **exact SSH hostname `strix3`** with `-o BatchMode=yes -o StrictHostKeyChecking=yes`. Configure `~/.ssh/config` on `strix4` with `Host strix3` → `10.10.10.103`, key-based auth, and pre-populate `known_hosts` on `strix4` (`ssh-keyscan 10.10.10.103 >> ~/.ssh/known_hosts`). Both nodes must have matching `$HOME` usernames on their respective machines (`pair.sh` passes `HOME="$HOME"`, so local usernames may differ: on our pair strix4's user is `cylon_halo4_ai` and strix3's user is `cylon_halo3_ai` — `$HOME` resolves locally on each side).
- `serve-1214.conf` pins `MASTER_IP=10.10.10.104` and `pair.sh` checks it; keep the same IPs or edit both `serve-1214.conf` and the `prepare` check in `pair.sh` (then update hash pins, section 7).

## 2. Software requirements

| Component | Verified version / path on our pair | Required for |
|---|---|---|
| ROCm | **ROCm 10.0** installed in **`$HOME/opt/rocm-10.0`** (`lib/libamdhip64.so.7` and `lib/llvm/lib` checked at startup) | Running `tensorfold-native` and `tf-dsv41-lanes` |
| ROCm `hipcc` | `/opt/rocm/bin/hipcc` (clang 23 on ROCm 10.0) or `$HOME/opt/rocm-10.0` `hipcc` | Building HIP kernel objects |
| Zig | **0.17.0** (`~/opt/zig/zig`) | Compiling host/engine Zig sources and CPU input tools |
| Loom SDK | **`hrx-loom` 0.3.0** from PyPI in a venv at `~/loom/.venv` (or `make SDK=<venv>/bin`) | `loom-compile`, which builds `build/ds41.hsaco` |
| `libibverbs` + Mellanox provider | System `libibverbs.so.1` with `/etc/libibverbs.d/mlx5.driver` (`libmlx5-rdmav64.so`) | RoCE v2 transport (unless using the bundled verbs libs from `runtime-oneproc`) |
| Python input-tool environment | Python 3.13 venv at `~/venvs/tfp-inputs` with exact pins in `host/tools/dsv41-hip/requirements-inputs.lock.txt` (`numpy 2.3.5`, `tokenizers 0.22.1`, `torch 2.9.0+cpu`) | `prepare_inputs.sh` and `verify_inputs.sh` (CPU-only, once per bundle) |
| AOT Triton aux kernel kit | Built once per Triton pin per `host/tools/dsv41-hip/tri/README.md` into `~/tfp/tri/kit/gfx1151` | `native-hip` build (`-Dhip-triton-kit=...`) and prompt aux kernels |
| systemd user session | `loginctl enable-linger "$USER"` and `XDG_RUNTIME_DIR=/run/user/$(id -u)` | Running `dsv41-1214-loom-ab.service` without an active login |
| Optional loopback tools | `curl`, `jq`, `python3` | `ExecStartPost` health check in the unit and health probes |

**Disk space needed per box:**
- Rank 0: checkpoint (~198.3 GiB for HF download cache/source) + Engram shards (~189.3 GiB) + rank 0 cache (~107.3 GB) + bundle tables (~1 GB) + ROCm + deployment ≈ **~500 GiB free** recommended during `prepare_inputs.sh` (peak temp before cleanup is higher if you keep the original HF snapshot alongside the bundle; you can place HF snapshot on one drive and rank cache on the same NVMe to avoid extra copies).
- Rank 1: Engram shards (~189.3 GiB, or uncompressed copy) + rank 1 cache (~107.3 GB) + kit/bundle ≈ **~310–420 GiB**.

## 3. Model weights, Engram tables and adapters (exact sources)

### 3.1 Base EXL3 checkpoint and Engram tables

Source repository: **`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`** (license **MIT**)
Pinned revision: **`8aa45ea4118eefed38765e226634c1ea4e34279a`**

URL: <https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw>

Quantization parameters verified from `model/config.json`:
- `quant_method`: `exl3`, `version`: `1.7.1`, `avg_bits`: **2.92** (`K2` trellis widths: mostly 5/6 bit with selective 8/10/12-bit layers), `codebook`: `mul1`, `head_bits`: 6, `mtp_bits`: 4, `out_scales`: `auto`.
- Original base weights: FP8 block-scaled (`weight_block_size` [32,32], expert fp4) `DeepSeek-V4.1-Flash-1214`.

The repo contains **41 non-Engram `.safetensors` weight shards** plus **2 external Engram `.safetensors` shards** (`model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`). On disk on our machine the full checkpoint directory `ds1214-exl3-v3-2.9bpw` is ~207.96 GB in `ls -la` bytes (~198.3 GiB).

Download with `huggingface_hub` (`pip install huggingface_hub`):

```bash
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --revision 8aa45ea4118eefed38765e226634c1ea4e34279a \
  --local-dir ~/models/tf-port/1214/ds1214-exl3-v3-2.9bpw
```

**External Engram directory layout (`TF_DS_ENGRAM` / `--engram`):**
The engine reads the two Engram safetensors files directly from one directory, keeping their exact filenames:

```bash
mkdir -p ~/models/tf-port/1214/ds1214-engram
cp -l ~/models/tf-port/1214/ds1214-exl3-v3-2.9bpw/model-00047-of-00048.safetensors \
      ~/models/tf-port/1214/ds1214-engram/model-00047-of-00048.safetensors 2>/dev/null || \
cp ~/models/tf-port/1214/ds1214-exl3-v3-2.9bpw/model-00047-of-00048.safetensors \
   ~/models/tf-port/1214/ds1214-engram/
cp ~/models/tf-port/1214/ds1214-exl3-v3-2.9bpw/model-00048-of-00048.safetensors \
   ~/models/tf-port/1214/ds1214-engram/
```

Exact verified SHA-256s and sizes (from `inputs_manifest.json` and `ds1214-engram.verified.json`):
- `model-00047-of-00048.safetensors`: **101,535,150,936 B**, SHA-256 `d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf`
- `model-00048-of-00048.safetensors`: **101,537,926,640 B**, SHA-256 `56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead`

Engram row counts (`engram_num_embeddings` in config): **384,006,168** and **384,016,682**. The engine's `failfast` build verifies at `EngramHost.init` that `sum(primes)` matches table row counts (`BadEngramTable` at startup rather than a crash mid-run).

**Rank 1's Engram path is different from rank 0's:**
- Rank 0 gets `TF_DS_ENGRAM=$ENGRAM_DIR` via env (`/home/cylon_halo4_ai/models/tf-port/1214/ds1214-engram`).
- Rank 1 gets its Engram directory via **argv `--engram`** on `tf-dsv41-lanes` (not env), computed from `ENGRAM_DIR` in `serve-1214.conf`.
- In our live `serve-1214.conf`:
  - rank 0 uses `~/models/tf-port/1214/ds1214-engram` (Btrfs `compress=zstd:1`),
  - rank 1 uses `~/models/tf-port/1214/ds1214-engram-plain-040119` — a **plain/uncompressed** copy of the same two files (named `040119`), because rank 1 handles the higher-order hash rows and uncompressed scales read faster on random lookups.
  - If you do not make a plain copy on rank 1, edit `serve-1214.conf` to remove the `if [[ $RANK == 1 ]]` override so rank 1 uses `ds1214-engram` too, and update `pair.sh`'s `config` hash pin (section 7).

### 3.2 Loop / TinyERC adapters

Fetched and SHA-256 verified by `deploy/1214-18091-production/adapters.sh`:

```bash
cd ~/loom/deepseek-v4.1-flash-1214-18091
bash adapters.sh fetch adapters   # writes adapters/tiny-erc1, adapters/tiny-erc3, adapters/loop-1214
bash adapters.sh check adapters   # re-verify hashes offline
```

Exact upstream sources pinned in `adapters.sh`:
- `tiny-erc3` (`TF_DS_TINYERC1` → adds profile `dsv41-1214-loom-ab-efficient`):
  `https://huggingface.co/JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3/resolve/43acfdccb245164c7ec072eb13be9502a997c3e8/checkpoints/tiny-erc3-goldilocks-dpo/mlx_1pass`
- `loop-1214` (`TF_DS_LOOP_MAX` → adds profile `dsv41-1214-loom-ab-wide-t1` when loaded):
  `https://huggingface.co/mixture88/DeepSeek-V4.1-Flash-1214-Loop/resolve/5e234edc344766c26495f7d7dce4173c83219d79`
- `tiny-erc1` (used only when `tiny-erc1` profile is selected):
  `https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter/resolve/84e121c178a6e9f4eb021f259cec765e4ee3d0ac/checkpoints/tiny-erc1`

Each adapter directory contains `loop.json`, `entry.safetensors`, `core/{adapter_config.json,adapter.safetensors}`, `coda/{adapter_config.json,adapter.safetensors}`.

### 3.3 Vision tower (optional, `MODALITIES=text_image`)

Live config serves text + image (`MODALITIES=text_image`). Rank 0 verifies `VISION_DIR/SHA256SUMS` against `VISION_MANIFEST_SHA256=393ba8d12f87ae713acf5d98ee090214a1ee864f7b1d07eae9383d2f20f9433b` and bias SHA `258d2a204b9ab241b0b58f79a4fbcf91d83f0e4dabdc7ed8ac85b4c10e558274` at `~/models/tf-port/1214/vision-8aa45ea4/tower`.
If you only want text serving, set `MODALITIES=text` in `serve-1214.conf` and update the `serve-1214.conf` hash pin in `pair.sh` (section 7).

## 4. Two ways to install

### Path A — Prebuilt self-contained one-process bundle (fastest to test)

Download from the GitHub release <https://github.com/BeebroxAI/loom-ds41/releases/tag/1214-strix-halo-encoder-20261230>:
`ds41-oneproc-runtime-20261230.tar.gz` (194 MiB) and `ds41-oneproc-runtime-20261230.tar.gz.sha256`.

What it contains and what is verified:
- `bin/` holds a small static launcher under four names: `ds41-rank0`, `ds41-rank1`, and the engine names `tensorfold-native` and `tf-dsv41-lanes` that `pair.sh` expects. It sets the library, driver and kernel paths, then replaces itself with the engine, so there is **one engine process per node**.
- `libexec/` holds the current `tensorfold-native` and `tf-dsv41-lanes`, with the hashes listed at the top of this guide.
- `lib/` holds the HIP/ROCm, LLVM and RDMA verbs libraries, including the `mlx5` provider that `IBV_DRIVERS` points at.
- `lib/rocblas/`, `lib/hipblaslt/` and the hidden `.kpack/` folder hold the BLAS libraries' GPU kernels.
- `share/hip/dsv41/` holds the HIP kernel kit that production runs (manifest `43c0b892…`).
- Host still needs kernel modules (`amdgpu`, `mlx5_core`) and glibc/kernel ABI compatibility, plus `sudo` if you choose to run `scripts/ssd-tweaks.sh --apply` (optional NVMe queue/readahead hints; the engine's own Engram I/O tuning is built into the binary).

Note: the bundle embeds the binaries, libraries and HIP kit — **it does not include model weights, rank caches, Engram tables, adapters or `serve-1214.conf`/`pair.sh` pins**. You still prepare those from sections 3, 5, 6 and 7. Section 5 also needs the CPU tools from Path B, step 2.

To run it, extract the bundle to the same path under the home folder on both nodes and check `SHA256SUMS` on each. Then add this line to the `[Service]` section of the unit file on rank 0, with the path relative to the home folder:

```ini
Environment=TF_DS_BIN_DIR=ds41-bundle/ds41-oneproc-runtime/bin
```

`pair.sh` then starts the bundled engine on both nodes. It still checks that ROCm is installed at `~/opt/rocm-10.0` and still uses the kernel kit named in `serve-1214.conf`; you can copy `share/hip/dsv41/` there. The full steps are in [`runtime-oneproc/README.md`](../runtime-oneproc/README.md).

### Path B — Full build from source (recommended for production)

Build on a machine with Zig 0.17, ROCm 10.0 `hipcc` and git. The deployment rule from TensorFold is **build on one clean committed tree, then copy the exact bytes to both ranks** (never build separately on the two nodes).

```bash
# 1. Clone and check out the exact production code tag
git clone https://github.com/BeebroxAI/loom-ds41.git
cd loom-ds41
git checkout 1214-18091-prod-encoder-20261230     # self-contained tree, includes the live pair.sh
ZB="bash host/tools/dsv41-hip/zig_build.sh -Drocm=$HOME/opt/rocm-10.0 -Dhipcc=$HOME/opt/rocm-10.0/bin/hipcc"

# 2. Build the CPU input tools (tf-dsv41-rank-cache, tf-dsv41-check), no GPU needed
$ZB dsv41-cpu

# 3. Build the kernels (build/ds41.hsaco, build/decode.hsaco) and the two rank binaries that embed them
make ranks

# 4. Build the gfx1151 HIP kernel kit
$ZB dsv41-hip-kit -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151

# 5. Unit tests (host and server), no GPU needed
$ZB test-dsv41-hip-host
$ZB test-server
```

These commands were run on a fresh clone of the tagged commit on 2026-12-30 and all succeeded. `zig_build.sh` finds Zig at `~/opt/zig/zig` (set `ZIG` to change it) and runs on cores 8-15 and 24-31. Zig prints `failed command:` for steps that only gave a warning, so judge a step by its exit code.

**Your binary hashes will differ from ours.** The fresh clone gave the same kernels and the same code and data sections as production, but not the same file hashes. What matters is that both nodes run the same files.

Build outputs:
- `host/zig-out/native-hip/bin/tensorfold-native` and `host/zig-out/native-hip/bin/tf-dsv41-lanes`
- HIP kernel kit directory `host/zig-out/native-hip/share/tensorfold/hip/gfx1151/dsv41/` (contains `manifest.json` with per-object SHA-256s; `TF_GPU_STRICT=1` in production requires every launched kernel to come from the kit manifest).
- Production still runs an earlier build of this kit (manifest `43c0b892…`, pinned in `pair.sh`). A fresh kit has a different manifest hash, so update that pin (section 7). We have not served with a kit built from this tag.

## 5. Prepare inputs bundle and rank caches (CPU-only, once per checkpoint)

Use the engine's built-in scripts (`host/tools/dsv41-hip/BUILD_AND_RUN.md` section 3):

```bash
python3 -m venv ~/venvs/tfp-inputs
~/venvs/tfp-inputs/bin/pip install -r host/tools/dsv41-hip/requirements-inputs.lock.txt

MODEL=~/models/tf-port/1214/ds1214-exl3-v3-2.9bpw
ENGRAM=~/models/tf-port/1214/ds1214-engram
BUNDLE=~/models/tf-port/inputs-tp2-8aa45ea4        # OUT_DIR must be new or empty
export TFP_BIN=$PWD/host/zig-out/dsv41-cpu/bin    # the CPU tools from Path B, step 2

# 4th argument ROWS = 1048576 so RoPE tables have 1,048,576 rows (default is only 65,536,
# which cannot serve CONTEXT=524288 — serve_lib.sh enforces CONTEXT <= rows - 49).
host/tools/dsv41-hip/prepare_inputs.sh "$MODEL" "$ENGRAM" "$BUNDLE" 1048576

H=$(sha256sum "$BUNDLE/inputs_manifest.json" | cut -d' ' -f1)
host/tools/dsv41-hip/verify_inputs.sh "$BUNDLE" 0 "$MODEL" "$ENGRAM" "$H"   # rank 0
host/tools/dsv41-hip/verify_inputs.sh "$BUNDLE" 1 "$MODEL" "$ENGRAM" "$H"   # rank 1
```

What `prepare_inputs.sh` creates and authenticates against pinned HF blob/LFS SHA-256 metadata:
- `model/` → only `config.json`, `tokenizer.json`, `chat_template.jinja` (**the weights do not live here — they live inside the pre-packed rank caches below**; the server takes `$BUNDLE/model` as its model/config path argument).
- `kit/` → `engram.json`, `rope.json`, and 4 float32 RoPE tables `rope-{plain,compressed}-{cos,sin}.f32` (134,217,728 bytes each = 1,048,576 rows × 128 B).
- `dsv41_token_map.json` (874,691 B) and `inventory.json` (~121.7 MB).
- **`rank0/rank-cache/rank0of2-<index_hash>.bin`** (~107.25 GB data, 143,744 entries) and **`rank1/rank-cache/rank1of2-<index_hash>.bin`** — per-rank pre-partitioned EXL3 weight caches built and byte-checked by `tf-dsv41-rank-cache` and `tf-dsv41-check --bytes 1`. DSpark draft weights are packed into the cache (`dspark: true`).

Distribution to both nodes:
1. Copy the bundle to `~/models/tf-port/inputs-tp2-8aa45ea4` on **both** `strix4` and `strix3` (rank 0 needs `rank0/rank-cache`, rank 1 needs `rank1/rank-cache`; keeping both caches or each node's own cache both work — `serve-1214.conf` selects `rank$RANK/rank-cache`).
2. Ensure both nodes also have the two Engram files under the directory configured in `serve-1214.conf` (`ds1214-engram` on rank 0, and `ds1214-engram-plain-040119` on rank 1 unless you changed that override).
3. Deploy the HIP kernel kit so `KIT_SUBDIR` in `serve-1214.conf` points at your built `dsv41` HIP kit with `manifest.json`:
   - Live config points `DEPLOY_DIR` at `$HOME/tfp-1214/deploy/0145d7f1e594` and `KIT_SUBDIR=native-hip/share/tensorfold/hip/gfx1151/dsv41` (so kit path is `~/tfp-1214/deploy/0145d7f1e594/native-hip/share/tensorfold/hip/gfx1151/dsv41`).
   - Or use `host/tools/dsv41-hip/deploy_rank0.sh` to create an immutable deployment tree and update `DEPLOY_DIR` and its hash pin in `pair.sh`.

## 6. Installing the `deploy/1214-18091-production/` folder on both nodes

On **both** `strix4` and `strix3`:

```bash
DEST=~/loom/deepseek-v4.1-flash-1214-18091
mkdir -p "$DEST"
# Copy your engine checkout (with host/ built) to $DEST on strix4, and rsync host/ + binaries to strix3
# (or check out tag 1214-18091-prod-encoder-20261230 and copy the same binaries into host/zig-out/native-hip/bin/ on both).

# Copy the 6 deployment files from main's deploy/1214-18091-production/ into $DEST:
cp pair.sh dsv41-1214-loom-ab.service serve-1214.conf adapters.sh Makefile switch.sh "$DEST/"
chmod 755 "$DEST/pair.sh" "$DEST/adapters.sh" "$DEST/switch.sh"
chmod 644 "$DEST/dsv41-1214-loom-ab.service" "$DEST/serve-1214.conf"

# Fetch SHA-pinned adapters into $DEST/adapters:
(cd "$DEST" && bash adapters.sh fetch adapters)

# Install systemd user unit:
mkdir -p ~/.config/systemd/user
ln -sf "$DEST/dsv41-1214-loom-ab.service" ~/.config/systemd/user/dsv41-1214-loom-ab.service
export XDG_RUNTIME_DIR=/run/user/$(id -u)
systemctl --user daemon-reload
loginctl enable-linger "$USER"    # once, so it runs without an interactive login
```

`pair.sh` requires the deployment directory on strix4 to be exactly `~/loom/deepseek-v4.1-flash-1214-18091` and hostname checks `strix4` / `strix3` (`hostname -s`). Also note `pair.sh` checks a vision manifest SHA and a kit manifest SHA in `prepare()` — update those constants in `pair.sh` if you built a fresh kit/vision tower (section 7).

## 7. Startup SHA-256 pins (`pair.sh` checks these before every start)

`pair.sh` is deliberately tamper-evident: it refuses to start on mismatched config, bundle, HIP kit, vision tower or engine binary hashes. If you rebuild from source or regenerate inputs, update **all four**:

| Pin | Where checked | Live value | How to compute for your build |
|---|---|---|---|
| `config` (SHA of `serve-1214.conf`) | `prepare()` in `pair.sh` | `209fb271e54f1b7e6f2fb38f811feed08cf761f59f8cb21d02d5b109f5cf3d3b` | `sha256sum $DEST/serve-1214.conf` |
| `BUNDLE_SHA256` (SHA of `inputs_manifest.json`) | Read from `$HOME/tfp-1214/run/conf/inputs.sha256` in `serve-1214.conf` (`prepare()` checks it is 64 hex chars) | `787f1ff4cc06cd4bbb22dba594df097c4d64a37846880d5700a6f32acbb1cf0e` | `mkdir -p ~/tfp-1214/run/conf && sha256sum $BUNDLE/inputs_manifest.json \| cut -d' ' -f1 > ~/tfp-1214/run/conf/inputs.sha256` — run on **both** nodes |
| `kit` (SHA of HIP kit `manifest.json`) | `prepare()` in `pair.sh` | `43c0b892b3395ef42eb71b90edceedb289e2a530acb69a4eca4b7ddf51d33f5b` | `sha256sum <kit>/manifest.json` |

Note on `B.sha256` in the deployment folder: `pair.sh` itself does not read `B.sha256` — it verifies `KIT/manifest.json` and `serve-1214.conf` and checks rank-0/rank-1 binary hash equality in `prepare()` (`cd "$BIN" && sha256sum tensorfold-native tf-dsv41-lanes | sha256sum`). `B.sha256` is an operator/provenance record updated by promotion/switch scripts. Keep `host/zig-out/native-hip/bin/{tensorfold-native,tf-dsv41-lanes}` byte-identical on both nodes.

Note `TF_DS_CONF` (`209fb271…`) and `TF_DS_BUNDLE` (`787f1ff4…`) are also embedded into the running engine's identity/handshake strings, so both ranks must present identical values.

## 8. `serve-1214.conf` and `pair.sh` profiles

### 8.1 `serve-1214.conf` fields (live production values)

| Field | Live value | Meaning |
|---|---|---|
| `WORLD` / `RANK0_HOST` / `RANK1_HOST` | `2` / `strix4` / `strix3` | TP world size and host names |
| `MASTER_IP` / `TP_PORT` | `10.10.10.104` / `29743` | Rank 0 TP listen address/port |
| `TRANSPORT` / `COLL_KIND` / `COLL_STAGING` | `rdma` / `rdma` / `dma` | RDMA write-with-immediate slot collective (DMA-registered staging) |
| `RDMA_IFNAME` / `RDMA_GID` | `enp101s0np0` / `5` | Interface and RoCE v2 IPv4 GID index |
| `TP_STRIPE` / `COLL_PROXY_STRIPE_KIB` | empty / `0` | Must be empty/0 for RDMA transport |
| `COLL_RTO_MIN_US` / `COLL_PROGRESS_MS` | `8000` / `30000` | RDMA retry timeout floor (µs) and progress report interval (ms) |
| `COLL_GPU_WAIT_S` / `COLL_GPU_WARN_S` | `60` / `2` | Collective GPU wait timeout (s) and warning threshold (s) |
| `COLL_SLOTS` / `COLL_SLOT_KIB` | `4` / `25664` | 4 collective slots of 25,104 KiB payload (sized so each slot holds a 25 MiB Engram transfer + margin) |
| `COLL_PROXY_CPU` | `6` | Proxy progress thread CPU core |
| `ENGINE_CPUS` | `0-5,8-21,24-31` | `taskset` CPU affinity mask for engine processes (pinned threads) |
| `DEPLOY_DIR` / `KIT_SUBDIR` | `$HOME/tfp-1214/deploy/0145d7f1e594` / `native-hip/share/tensorfold/hip/gfx1151/dsv41` | Location of deployed `hip-kit` (`--hip-kit` on rank 1, `TENSORFOLD_HIP_KERNELS` on rank 0) |
| `BUNDLE` / `MODEL_DIR` / `RANK_CACHE` / `DS_KIT` / `TOKEN_MAP` | `$BUNDLE` tree paths | Model config dir, per-rank rank cache, RoPE/Engram constants, token map |
| `BUNDLE_SHA256` | `$(<"$HOME/tfp-1214/run/conf/inputs.sha256")` | SHA-256 of `inputs_manifest.json`, read from `~/tfp-1214/run/conf/inputs.sha256` (must exist on both nodes, same value on both) |
| `ENGRAM_DIR` | rank 0 `ds1214-engram`, rank 1 `ds1214-engram-plain-040119` | Local Engram tables directory (section 3.1) |
| `CONTEXT` / `POOL` / `STREAMS` / `PARALLEL` | `524288` / `1048576` / `2` (overridden to 4 in unit) / `2` | Max per-request context; shared KV token pool across streams; concurrent request slots |
| `ROUND_ROWS` / `DRAFTS` / `DRAFT_BYPASS_AT` | `16` / `1` / `0` | Max verify rows per speculative round (DSpark drafts) |
| `MODALITIES` | `text_image` | `text` or `text_image` |
| `GRAPH` / `GRAPHS` / `REPLAY_FLOOR` | `1` | HIP graph capture + concurrent graph segment scheduler (`TF_DS_GRAPHS=1`) |
| `L2_PREFETCH` / `HC_INLINE` / `AUX` | `1` / `1` / `hip` | Engram scale L2 prefetch, fused mHC residual mix, HIP auxiliary kernels |
| `ROUND_MS` / `DRAFT_MS` | `32.7,39.7,…,94.4` / `0` | Speculative round-time cost profile per draft width and solo chain |
| `MEMORY_LIMIT_GB` / `MEMORY_RESERVE_GIB` / `PEAK_GIB` | `110` / `6` / `100` | `TENSORFOLD_HIP_MEMORY_LIMIT_GB=110`, reserve 6 GiB, preflight requires ≥ `PEAK_GIB` (100 GiB) free GTT (`serve_idle` also checks `PEAK_GIB + 8` MemAvailable) |
| `HIP_DEVICE` / `GPU_STRICT` | `0` / `1` | GPU index 0; strict kernel-manifest mode (refuses non-kit kernels) |
| `SERVE_HOST` / `SERVE_PORT` / `SERVE_NAME` | `192.168.88.240` / `18091` / `dsv41-1214-loom-ab` | HTTP bind address, port and base model name in `serve-1214.conf` (older `:18089` / `dsv41-1214-loom` configs belong to the separate non-AB kit) |
| `TEMPERATURE` / `MAX_TOKENS` / `TOP_K_MAX` | `0` / `32768` / `40` | Default greedy decode; per-request token cap 32,768 |
| `THINKING` | `0` | Thinking off by default on non-reasoning requests (`--no-thinking` argv) |

### 8.2 `pair.sh` modes, profile flags and unit environment

`pair.sh` modes:
- `./pair.sh` (no args) — preflight inspection of both machines (no server started).
- `./pair.sh --dry-run` — prints resolved `SERVE_ENV` and `SERVE_CMD` on both ranks without starting (`--dry-run` also validates binary SHA equality across ranks).
- `./pair.sh --serve` — full logits-verify path.
- `./pair.sh --serve-compact` — **production default**: `--serve` with compact greedy block-winner exchange (`TF_DS_COMPACT_GREEDY=1`) instead of full logits on unconstrained greedy decode.

How production's systemd unit drives `pair.sh`:
- `ExecStart=%h/loom/deepseek-v4.1-flash-1214-18091/pair.sh --serve-compact`
- Unit environment:
  - `TF_DS_DSPARK=1` (DSpark speculative decoding enabled)
  - `TF_DS_INTERACTIVE=1` (interactive serving mode; rank 0 binds `SERVE_HOST=192.168.88.240` and `SERVE_PORT=18091` from `serve-1214.conf`)
  - `TF_DS_STREAMS=4` (4 concurrent request slots sharing the 1,048,576-token KV pool — two 512K allocations fill the pool)
  - `TF_DS_ENABLE_TINYERC1=1` (loads `adapters/tiny-erc3` → adds profile `-efficient`)
  - `TF_DS_ENABLE_WIDE_T1=1` (loads `adapters/loop-1214` via `TF_DS_LOOP_MAX` → adds profile `-wide-t1`)
  - `TF_DS_ENABLE_LOOP_MAX=0` (profile `-max` off; `1` adds it)
  - `TF_DS_PREFETCH_FFN_MIB=16` (feed-forward weight prefetch; `pair.sh` defaults to 8)
  - `TF_DS_TOWER_SLICE_MS=50` (pictures are encoded in turns of about 50 ms while replies run; `pair.sh` defaults to `0`, off)
  - `EnvironmentFile=-%t/%n.profiles` — BeebroxAIDash stages adapter selections here before starting (`dsv41-1214-loom-ab.service.profiles` in `$XDG_RUNTIME_DIR`), removed by `ExecStopPost` on clean stop.
- Current production `/v1/models` returns **3 model IDs**:
  - `dsv41-1214-loom-ab` (base L1 profile, `profile == 0` — greedy output here is the bit-exact L1 reference)
  - `dsv41-1214-loom-ab-efficient` (`TinyERC3` loop adapter, non-L1 profile)
  - `dsv41-1214-loom-ab-wide-t1` (`loop-1214` adapter in one pass, non-L1 profile)

Profiles and BeebroxAIDash:
- After a load, BeebroxAIDash compares the served model IDs with the `loadProfiles` entry it used, so that entry must list the same IDs the server publishes.
- `pair.sh` preflight refuses to start if:
  - `halogen-gpu-watchdog.timer` is active (legacy GPU watchdog must be disabled),
  - the last GPU SMU journal line says `SMU: No response` (GPU power firmware hung this boot — **reboot the node** before loading),
  - `/var/tmp/halo-gpu.lock` flock is busy, free GTT < `PEAK_GIB` (100 GiB), `llama-server`/`loom-serve` running, or HTTP/TP ports busy,
  - binaries differ between ranks or `B.sha256` fails.

## 9. Exact verified file SHA-256s for `deploy/1214-18091-production/`

```
cdf3d082fa3d091946578442aa6004c198e52ff4c61c5277a18295f2686259cd  pair.sh
1944b10ad7d24ef6c77f92137ecb67faaef1066f3ddb6401f470db0a6840fd4f  dsv41-1214-loom-ab.service
209fb271e54f1b7e6f2fb38f811feed08cf761f59f8cb21d02d5b109f5cf3d3b  serve-1214.conf
7f164cf1a21aa5eece15ef5d3b39df2022968e03e052a66fadad934ee7863701  adapters.sh
0b32af58230bfa59b01861016b9bcfa6e88312241c25067a63846b6e40a341f6  Makefile
a63cb3b0efe067610002886fd54fe52a9049f3ac28cb5bf08087cffa93717b7b  switch.sh
```

These files are identical to the copies in tag `1214-18091-prod-encoder-20261230`, except `Makefile`: the tag's copy also lists the new image kernels as a build dependency. It is only used for building.

## 10. Complete runtime environment-variable reference (live production process)

Captured from `/proc/<rank0 pid>/environ` and rank 1 `/proc/<pid>/cmdline` on the healthy production pair. `serve_lib.sh` sets these; they are listed here so you know every knob without reading shell code.

| Variable | Live value | Purpose |
|---|---|---|
| `LD_LIBRARY_PATH` | `$HOME/opt/rocm-10.0/lib:$HOME/opt/rocm-10.0/lib/llvm/lib` | ROCm shared libs (overridden automatically by `ds41-rank*` launchers in bundle mode) |
| `ROCM_PATH` | `$HOME/opt/rocm-10.0` | HIP/ROCm install root |
| `TENSORFOLD_HIP_KERNELS` | `<deploy>/native-hip/share/tensorfold/hip/gfx1151/dsv41` | Rank 0 HIP kernel kit path (rank 1 receives `--hip-kit` on argv) |
| `TENSORFOLD_HIP_MEMORY_LIMIT_GB` | `110` | HIP allocator ceiling in GiB |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `6` | Host memory reserve margin |
| `TENSORFOLD_SSE_KEEPALIVE` | `15` | SSE keepalive interval (s) |
| `TF_HIP_DEVICE` | `0` | HIP device ordinal |
| `TF_GPU_STRICT` | `1` | Strict kit-manifest kernel enforcement |
| `TF_TP_WORLD` / `TF_TP_MASTER` / `TF_TP_PORT` | `2` / `10.10.10.104` / `29743` | Tensor-parallel world and rendezvous |
| `TF_COLL_KIND` | `rdma` | RDMA collective transport |
| `TF_COLL_STAGING` | `dma` | DMA-registered RDMA staging |
| `TF_COLL_SLOTS` / `TF_COLL_SLOT_KIB` | `4` / `25664` | Collective ring slots and slot size in KiB |
| `TF_COLL_PROXY_CPU` | `6` | RDMA proxy CPU pinning |
| `TF_COLL_STRIPE_MIB` | `0` | Striping disabled for RDMA |
| `TF_COLL_RTO_MIN_US` | `8000` | Minimum RDMA retry timeout (µs) |
| `TF_COLL_PROGRESS_MS` | `30000` | Collective progress interval (ms) |
| `TF_COLL_GPU_WAIT_S` / `TF_COLL_GPU_WARN_S` | `60` / `2` | Collective timeout and slow-wait warning (s) |
| `TF_RDMA_IFNAME` / `TF_RDMA_GID_INDEX` | `enp101s0np0` / `5` | RDMA interface and GID index |
| `TF_DS_KIT` / `TF_DS_TOKEN_MAP` / `TF_DS_CONF` / `TF_DS_BUNDLE` / `TF_DS_DEPLOY` | Bundle/kit hashes & paths | Identity and input paths |
| `TF_DS_RANK_CACHE` | `$BUNDLE/rank0/rank-cache` (rank 0; rank 1 gets argv path `rank1/rank-cache`) | Per-rank packed EXL3 weights |
| `TF_DS_ENGRAM` | `$HOME/models/tf-port/1214/ds1214-engram` (rank 0; rank 1 gets `--engram`) | Engram tables directory |
| `TF_DS_POOL` | `1048576` | KV token pool size (`--pool 1048576`) |
| `TF_DS_STREAMS` | `4` | Request slots (`--parallel 4`) |
| `TF_DS_ROUND_ROWS` | `16` | Max DSpark verify rows (`--round-rows 16`) |
| `TF_DS_DSPARK` (unit) / `TF_DS_ROUND_MS` / `TF_DS_SOLO_MS` | DSpark on; round cost profiles | Speculative scheduler timing model |
| `TF_DS_GRAPHS` | `1` | HIP graph capture enabled |
| `TF_DS_HC_INLINE` | `1` | Fused residual/hyper-connection mix |
| `TF_DS_HC_SIDE` | `0` | Side-stream hyper-connection off |
| `TF_DS_AUX` | `hip` | Auxiliary kernels on HIP |
| `TF_DS_SCALE_WARM` | `1` | Rank-local Engram scale read-ahead warm at chunk start |
| `TF_DS_PROMPT_READS` | `protected` | Protected RowSet dedup for prompt Engram reads |
| `TF_DS_PROMPT_QD` | `0` | Buffered reader pool queue depth (0 = 128-reader default pool) |
| `TF_DS_WEIGHT_CACHE` (rank 1) | `buffered` | Rank 1 buffered Engram weight reads with RowSet/fadvise policy |
| `TF_DS_L2_PREFETCH` | `1` | L2 Engram prefetch |
| `TF_DS_FILL_SLICE_ROWS` / `TF_DS_PREFILL_SPLIT` | `1024` / `256` | Concurrent prefill chunk slicing to interleave decode |
| `TF_FILL_SHARE` / `TF_FILL_CUT_IN` / `TF_FILL_SLICE_MS` | `25` / `4096` / `1000` | Prefill fair-share % per decode round and cut-in threshold |
| `TF_DS_INDEX_TOPK` / `TF_DS_SPARSE_INDEX` | `1` / `1` | Sparse DSA top-k indexer |
| `TF_DS_REPLAY_FLOOR` | `1` | Replay floor threshold for graphs |
| `TF_DS_ARENA_GIB` | `0` | Extra arena allocation (0 = disabled) |
| `TF_DS_COMPACT_GREEDY` | `1` | Compact greedy block-winner exchange (`--serve-compact`) |
| `TF_DS_POLICY` / `TF_DS_DRAFT_BYPASS_AT` / `TF_DS_DRAFT_MS` | `off` / `0` / `0` | DSpark policy mode off by default |
| `TF_DS_MODALITIES` / `TF_DS_VISION_DIR` / `TF_DS_IMAGE_TOKENS` / `TF_DS_IMAGE_ROWS_CACHE_MIB` | `text_image` / tower path / `32768` / `96` | Vision input handling |
| `TF_DS_TINYERC1` / `TF_DS_LOOP_MAX` | `adapters/tiny-erc3` / `adapters/loop-1214` | Loaded adapter directories (env present when flags enabled) |
| `TF_DS_PREFETCH_FFN_MIB` | `16` | Feed-forward weights prefetched into the GPU cache (MiB, 0 to 24) |
| `TF_DS_TOWER_SLICE_MS` (rank 0) | `50` | While replies run, encode pictures in turns of about this many ms (0 to 9999; 0 = off, pictures encode freely beside replies) |
| `TF_DS_GRAPHS_MAX` | `96` | Cap on captured HIP graphs (0 = no cap) |
| `TF_DS_EMBED_FILE` | `0` | `1` reads the token embedding from the rank cache on disk (experimental) |

### Fail-fast and unit lifecycle (production)

- **Engram fail-fast (`failfast` build):** any local Engram disk-read fault (`EngramFault` — EIO, short read, AIO failure, missing file, unmapped row) is treated as pair-fatal:
  - Rank 1 exits immediately via `_exit(1)` (measured **~0.195 s**), closing its link socket cleanly rather than unwinding through broken NCCL/collectives.
  - Rank 0 notices link close and exits with **status 3** (`pair_exit`) within **~0.935 s**.
  - HTTP requests in flight return an error in **~0.36 s** instead of hanging 30 s until collective timeout.
- Unit `RestartForceExitStatus=3 255` and `RestartSec=150s`: a peer disconnect/fail-fast exit lets systemd restart cleanly after GPU cleanup; `ExecStopPost` clears the BeebroxAIDash `.profiles` file on clean `systemd` stop (`SERVICE_RESULT=success`).
- Unit memory guard: `MemoryMax=111G`, `MemorySwapMax=0`, plus `pair.sh`'s memory-pressure monitor stops the pair if `MemAvailable` stays below 3–4 GiB.

### Starting, stopping and troubleshooting

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
# Start (or restart) cleanly on both nodes:
systemctl --user start dsv41-1214-loom-ab.service
# Watch readiness:
until curl -fs --max-time 2 http://192.168.88.240:18091/health | jq -e '.status=="ok" and .warming==false'; do sleep 3; done
```

- **Typical startup time when warm/clean:** ~40–60 s to model ready; full graph warm-up and first-turn verification typically finish within 1–4 minutes (`ExecStartPost` waits until `warming == false`, `TimeoutStartSec=330`).
- **Transient startup `FrameTooLong` rendezvous flake:** occasionally rank 1 exits during initial link handshake (`dsv41: engine cannot load: error.FrameTooLong`), causing rank 0 to exit and the unit to enter `failed (exit-code)`. Clean recovery: `systemctl --user stop dsv41-1214-loom-ab.service`, verify zero leftover `tensorfold-native` / `tf-dsv41-lanes` processes and free `flock /var/tmp/halo-gpu.lock`, run `systemctl --user reset-failed dsv41-1214-loom-ab.service`, then `systemctl --user start` again.
- **Offload to free RAM / page cache (`GTT` dominates):** GPU GTT holds ~105–108 GiB per node after loading. Clean `systemctl --user stop` releases GTT down to <0.5 GiB and `Shmem` from ~3.9 GiB to ~0, restoring `MemAvailable` from ~5 GiB to **~117 GiB**. Page-cache-only drops (`echo 3 > /proc/sys/vm/drop_caches`, root) free only a few extra GB and do not touch GPU GTT.
- **BeebroxAIDash integration:** add/select slot `dsv41-1214-loom-ab` on `strix4` port `18091` with systemd unit `dsv41-1214-loom-ab.service`. BeebroxAIDash identifies rank processes by executable path containing `/loom/deepseek-v4.1-flash-1214-18091/` — keep binaries at that path (not an external `TF_DS_BIN_DIR`) so BeebroxAIDash marks the slot `phase: ready` instead of `unverified`. Load via BeebroxAIDash's Load button with profile `l1` or `l2` so its post-load warm-up check completes.

## 11. Quick smoke test

```bash
curl -s http://192.168.88.240:18091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41-1214-loom-ab","messages":[{"role":"user","content":"What is 27*19? Answer with just the number."}],"max_tokens":32,"temperature":0}'
# Expected answer: 513 (verified live 2026-12-24).
```
