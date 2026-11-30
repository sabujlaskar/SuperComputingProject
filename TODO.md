# TODO (in implementation order)

For each step: implement -> review code -> add Slurm script -> run on HPRC -> check results -> next step.

## Step 0: Checks on HPRC
- [x] FA-1 and FA-2 environments; `verify.py` passes for both
- [x] NVML power and energy counter readable
- [ ] Nsight Compute (`ncu`) can read hardware counters
- [ ] Throttle reasons readable
- [ ] FA-2 builds from source (needed from Step 4)
- [ ] A batch job runs end to end with `sbatch`

## Step 1: Metrics collection
- [ ] Power over time (save the trace)
- [ ] Average power and total power (define "total power" as the whole-board reading)
- [ ] Energy per call and total energy
- [ ] SM clock, memory clock, temperature, throttle reasons
- [ ] Record workload, kernel configuration, GPU name and timestamp with every result
- [ ] Check repeatability on the baseline (batch 8, N 4096, 8 heads, dim 64)

## Step 2: Shape sweeps
- [ ] Sequence length
- [ ] Batch size
- [ ] Number of heads
- [ ] Head dimension
- [ ] Model shapes (attention dimensions of chosen models)

## Step 3: Shared-memory and resource details (default kernel)
- [ ] Shared memory per thread, warp, thread block, SM and GPU
- [ ] Registers per thread, thread blocks per SM, occupancy (confirm with `ncu`)
- [ ] Tensor Core utilization (`ncu`)

## Step 4: Tile size and warps (source build)
- [ ] Tile M and N
- [ ] Warps per block
- [ ] For each configuration: build, `verify.py`, resource details and Tensor Core utilization as in Step 3

## Step 5: Shared-memory modes
- [ ] Q in registers
- [ ] Shared Q/K memory

## Step 6: Split-KV
- [ ] Split-KV on and off
- [ ] Number of splits

## Step 7: Stall scenarios
- [ ] Scenarios where warps / threads stall
- [ ] Scenarios where thread blocks cannot be scheduled (low occupancy)
- [ ] Scenarios where SMs are idle
- [ ] Confirm each with `ncu`, and measure its power and energy

## Step 8: Precision
- [ ] fp16 and bf16

## Step 9: Causal mask
- [ ] Causal mask on and off with synthetic inputs (real models in Step 13)

## Step 10: Prefill and decode
- [ ] Prefill
- [ ] Decode (with a key/value cache)

## Step 11: Grouped-query attention
- [ ] Fewer key/value heads than query heads (FA-2 only)

## Step 12: Training
- [ ] Forward and backward pass

## Step 13: Models and datasets
- [ ] Choose models (causal and non-causal) and datasets
- [ ] Run them with the matching mask setting

## Step 14: Continuous batching
- [ ] Padded requests
- [ ] Variable-length requests
- [ ] Requests joining and leaving the batch over time

## Step 15: Final analysis
- [ ] For each workload, find the fastest configuration
- [ ] Find the lowest-energy configuration within 5% of the fastest one's time
- [ ] Compare how this changes across workloads
