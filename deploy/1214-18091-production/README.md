# `deploy/1214-18091-production/` — byte-exact live deployment files

These files are copied verbatim from the running production pair (`strix4` rank 0 on `192.168.88.240:18091` + `strix3` rank 1), running the Engram fail-fast engine from branch `agent/ds41-18091-engram-failfast`, tag `1214-18091-prod-failfast-20261223`.

## SHA-256 manifest

```
de70d6e8e7d0b74f15654659f77c56e3f93496731328fdd45bcb98a06790d3a3  pair.sh
7182c03dd04e232c55a089dbbc75d8238c1edddf2707d6e27a8e96666dd97393  dsv41-1214-loom-ab.service
209fb271e54f1b7e6f2fb38f811feed08cf761f59f8cb21d02d5b109f5cf3d3b  serve-1214.conf
7f164cf1a21aa5eece15ef5d3b39df2022968e03e052a66fadad934ee7863701  adapters.sh
0b32af58230bfa59b01861016b9bcfa6e88312241c25067a63846b6e40a341f6  Makefile
a63cb3b0efe067610002886fd54fe52a9049f3ac28cb5bf08087cffa93717b7b  switch.sh
```

Note: `pair.sh` differs from `75b1c5a:pair.sh` only by the `TF_DS_ENABLE_WIDE_T1` decoupling (allowing `-wide-t1` adapter availability independent of `TF_DS_ENABLE_LOOP_MAX`), which is what production runs today.

## Install

Put these in `~/loom/deepseek-v4.1-flash-1214-18091/` on **both** nodes together with `host/` (built from tag `1214-18091-prod-failfast-20261223` — see `docs/INSTALLATION.md` for full steps) and symlink the unit into `~/.config/systemd/user/`. Keep the binaries at `host/zig-out/native-hip/bin/` inside that folder so BeebroxAIDash's rank-path ownership check (`/loom/deepseek-v4.1-flash-1214-18091/`) recognizes them.
