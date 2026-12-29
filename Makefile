SDK ?= $(HOME)/loom/.venv/bin
ROCM ?= $(HOME)/opt/rocm-10.0
PYTHON ?= $(HOME)/venvs/tfp-inputs/bin/python
KIT ?= $(HOME)/tfp-1214/deploy/0145d7f1e594/native-hip/share/tensorfold/hip/gfx1151/dsv41
BUNDLE ?= $(HOME)/models/tf-port/inputs-tp2-8aa45ea4
BIN := host/zig-out/native-hip/bin
LOCK := flock -w 60 -E 75 /var/tmp/halo-gpu.lock

.DELETE_ON_ERROR:
.PHONY: all ranks cpu check compare heads index lora workspace
all: ranks

build/ds41.loom: kernels/exl3.py
	mkdir -p $(@D)
	python3 -m kernels.exl3 >$@

build/ds41.hsaco: build/ds41.loom
	$(SDK)/loom-compile --target=amdgpu:gfx1151 --format=amdgpu-hsaco --artifact-manifest=details $< --output=$@

HIP_SRC := host/zig/kernels/hip/dsv41
build/decode.hsaco: kernels/decode.hip kernels/gather.hip kernels/experts.hip kernels/greedy.hip kernels/prefill.hip \
		kernels/index.hip kernels/dense_f16.hip kernels/lora.hip kernels/workspace.hip kernels/vision_wmma.hip $(HIP_SRC)/aux_index.hip \
		$(HIP_SRC)/exl3.hip $(HIP_SRC)/exl3_pf.hip $(HIP_SRC)/coll.hip $(HIP_SRC)/abi.h
	mkdir -p $(@D)
	$(ROCM)/bin/hipcc --offload-arch=gfx1151 --offload-device-only --no-gpu-bundle-output -O3 -std=c++20 \
		-fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee \
		-D__HIP_PLATFORM_AMD__ -I$(HIP_SRC) $< -o $@

ZIG_BUILD := bash host/tools/dsv41-hip/zig_build.sh -Drocm=$(ROCM) -Dhipcc=$(ROCM)/bin/hipcc
cpu:
	$(ZIG_BUILD) dsv41-cpu --summary all

ranks: build/ds41.hsaco build/decode.hsaco
	$(ZIG_BUILD) ds41-loom --summary all

build/compare build/index build/lora build/workspace: build/%: tests/%.cpp runtime/hip_launch.hpp $(HIP_SRC)/abi.h
	mkdir -p $(@D)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include -Ihost/zig/kernels/hip/dsv41 -Iruntime $< -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lamdhip64 -o $@

compare: build/ds41.hsaco build/compare
	OPENBLAS_NUM_THREADS=1 $(LOCK) $(PYTHON) -m tests.compare

lora: build/decode.hsaco build/lora
	OPENBLAS_NUM_THREADS=1 $(LOCK) $(PYTHON) -m tests.lora "$(ADAPTER)"

workspace: build/decode.hsaco build/workspace
	OPENBLAS_NUM_THREADS=1 $(LOCK) $(PYTHON) -m tests.workspace "$(ADAPTER)"

INDEX_MODULES = 'def aligned: all(.triton.params[]?; .div16); \
		def pick($$id; test): first(.kernels[] | select(.id == $$id and aligned and test)) | $$kit + .object; \
		pick("aux.topk_indices"; true), pick("aux.index_rows"; true), pick("tri._topk_finish"; .triton.consts.KK.int == 512), \
		pick("tri._score_keys"; .triton.consts.HAS_TMAX.int == 1), pick("tri._gather_tiles"; true), \
		pick("tri._index_score"; .triton.consts | .HAS_BASE.int == 1 and .KEYS.int == 0), \
		pick("tri._index_score"; .triton.consts | .HAS_BASE.int == 1 and .DEAD_PAD.int == 1 and .HAS_CAND.int == 0), \
		pick("tri._topk_sel"; .triton.consts | .N.int == 4096 and .KK.int == 512), \
		pick("tri._index_score_cand"; .triton.consts.HAS_BASE.int == 1)'
index: build/decode.hsaco build/index
	$(LOCK) build/index $< $$(jq -r --arg kit "$(KIT)/" $(INDEX_MODULES) $(KIT)/manifest.json)

heads: export TF_GPU_STRICT=1
heads: ranks
	$(LOCK) $(BIN)/loom-head $(KIT) $(BUNDLE)/rank0/rank-cache 0
	$(LOCK) $(BIN)/loom-head $(KIT) $(BUNDLE)/rank1/rank-cache 1

.NOTPARALLEL: check
check: compare heads
