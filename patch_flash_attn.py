"""Patch the FlashAttention 2.5.6 source so tile size and warps can be chosen at run time. After building,
FA_TILE="M,N,warps,q_in_regs,share_qk" (the last two 0 or 1) selects one of CONFIGS
for the forward pass (head dimension 64 or 128, no dropout). Without FA_TILE the package behaves as before. Used by setup_fa2_tiles.sh.
"""
import os
import sys

# (tile M, tile N, warps) compiled into the build. M must be a multiple of 16 * warps.
TILES = [
    (64, 64, 4), (64, 128, 4), (64, 256, 4), (128, 64, 4), (128, 128, 4), (256, 64, 4),
    (128, 64, 2), (128, 128, 2), (128, 64, 8), (128, 128, 8),
]
# These tiles are also compiled with Q in registers, and with Q/K sharing memory (which keeps Q
# in registers too)
SMEM_MODE_TILES = [(64, 64, 4), (128, 64, 4), (128, 128, 4)]

# (M, N, warps, q_in_regs, share_qk)
CONFIGS = [tile + (0, 0) for tile in TILES]
CONFIGS += [tile + mode for tile in SMEM_MODE_TILES for mode in ((1, 0), (1, 1))]

LAUNCHER = r"""
// ---- energy study: kernel chosen with FA_TILE="M,N,warps,q_in_regs,share_qk" ----
template<typename Kernel_traits, bool Is_causal>
void run_flash_fwd_tile(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.b, params.h);
    const bool is_even_MN = params.cu_seqlens_q == nullptr && params.cu_seqlens_k == nullptr && params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    BOOL_SWITCH(is_even_MN, IsEvenMNConst, [&] {
        auto kernel = &flash_fwd_kernel<Kernel_traits, false, Is_causal, false, false, IsEvenMNConst, true, false>;
        if (smem_size >= 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}

template<typename T, int Headdim>
void run_flash_fwd_chosen_tile(const char *tile, Flash_fwd_params &params, cudaStream_t stream) {
    int m = 0, n = 0, warps = 0, q_regs = 0, share = 0;
    TORCH_CHECK(std::sscanf(tile, "%d,%d,%d,%d,%d", &m, &n, &warps, &q_regs, &share) == 5,
                "FA_TILE must be M,N,warps,q_in_regs,share_qk");
    const bool is_local = (params.window_size_left >= 0 || params.window_size_right >= 0) && !params.is_causal;
    TORCH_CHECK(params.p_dropout == 1.f && params.d == Headdim && params.p_ptr == nullptr
                && params.alibi_slopes_ptr == nullptr && !is_local,
                "FA_TILE does not support dropout, local attention, alibi or returning softmax");
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
@CASES@
        TORCH_CHECK(false, "this FA_TILE was not compiled: ", tile);
    });
}

"""

CASE = """        if (m == {m} && n == {n} && warps == {w} && q_regs == {q} && share == {s}) {{
            run_flash_fwd_tile<Flash_fwd_kernel_traits<Headdim, {m}, {n}, {w}, {cq}, {cs}, T>, Is_causal>(params, stream);
            return;
        }}"""

HOOK = """    const char *tile = std::getenv("FA_TILE");
    if (tile && *tile) {{
        run_flash_fwd_chosen_tile<T, {dim}>(tile, params, stream);
        return;
    }}
"""

# Split-KV has its own fixed tile sizes, so it is switched off when a tile is chosen
NO_SPLIT = """    params.num_splits = num_splits;
    const char *tile = std::getenv("FA_TILE");
    if (tile && *tile) {
        TORCH_CHECK(head_size == 64 || head_size == 128, "FA_TILE needs head dimension 64 or 128");
        params.num_splits = 1;
        return;
    }
"""


def edit(path, old, new):
    with open(path) as f:
        text = f.read()
    if text.count(old) != 1:
        raise SystemExit(f"{path}: expected exactly one match for {old!r}, found {text.count(old)}")
    with open(path, "w") as f:
        f.write(text.replace(old, new))


def main():
    root = sys.argv[1]
    launch = os.path.join(root, "csrc/flash_attn/src/flash_fwd_launch_template.h")
    cpp = ("false", "true")
    cases = "\n".join(CASE.format(m=m, n=n, w=w, q=q, s=s, cq=cpp[q], cs=cpp[s])
                      for m, n, w, q, s in CONFIGS)
    first = "template<typename T>\nvoid run_mha_fwd_hdim32("
    edit(launch, first, LAUNCHER.replace("@CASES@", cases).lstrip("\n") + first)
    for dim in (64, 128):
        start = (f"void run_mha_fwd_hdim{dim}(Flash_fwd_params &params, cudaStream_t stream) {{\n"
                 f"    constexpr static int Headdim = {dim};\n")
        edit(launch, start, start + HOOK.format(dim=dim))
    edit(launch, '#include <ATen/cuda/CUDAContext.h>\n',
         '#include <cstdio>\n#include <cstdlib>\n#include <ATen/cuda/CUDAContext.h>\n')

    api = os.path.join(root, "csrc/flash_attn/flash_api.cpp")
    edit(api, "    params.num_splits = num_splits;\n", NO_SPLIT)
    edit(api, '#include <torch/python.h>\n', '#include <cstdlib>\n#include <torch/python.h>\n')

    # Build for the A100 only (sm_80); also building for sm_90 would double the compile time
    edit(os.path.join(root, "setup.py"), '            cc_flag.append("arch=compute_90,code=sm_90")\n',
         '            cc_flag.pop()  # energy study: no sm_90\n')

    # Lets the Python scripts check that this is the patched build
    with open(os.path.join(root, "flash_attn/__init__.py"), "a") as f:
        f.write(f"\nTILE_CHOICES = {[','.join(map(str, c)) for c in CONFIGS]}\n")
    print(f"patched {root}: {len(CONFIGS)} kernel configurations")


if __name__ == "__main__":
    main()
