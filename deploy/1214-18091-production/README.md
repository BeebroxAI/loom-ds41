# `deploy/1214-18091-production/` — byte-exact live deployment files

These files are copied verbatim from the running production pair (`strix4` rank 0 on `192.168.88.240:18091` + `strix3` rank 1), running the engine from branch `agent/ds41-18091-fp8-20261225`, tag `1214-18091-prod-fp8-20261225`.

## SHA-256 manifest

```
5617bc7c0b0864bce4c8aee23078c45a231143559789e7a2200f7d52062e5cbd  pair.sh
55c901a93d9813af5dec6da65650e0f42016d3f4152bbd5a232ba117c5664563  dsv41-1214-loom-ab.service
209fb271e54f1b7e6f2fb38f811feed08cf761f59f8cb21d02d5b109f5cf3d3b  serve-1214.conf
7f164cf1a21aa5eece15ef5d3b39df2022968e03e052a66fadad934ee7863701  adapters.sh
0b32af58230bfa59b01861016b9bcfa6e88312241c25067a63846b6e40a341f6  Makefile
a63cb3b0efe067610002886fd54fe52a9049f3ac28cb5bf08087cffa93717b7b  switch.sh
```

All six files are identical to the copies in the tag.

## Install

Put these in `~/loom/deepseek-v4.1-flash-1214-18091/` on **both** nodes together with `host/` (built from tag `1214-18091-prod-fp8-20261225` — see `docs/INSTALLATION.md` for full steps) and symlink the unit into `~/.config/systemd/user/`. Keep the binaries at `host/zig-out/native-hip/bin/` inside that folder so BeebroxAIDash's rank-path ownership check (`/loom/deepseek-v4.1-flash-1214-18091/`) recognizes them.
