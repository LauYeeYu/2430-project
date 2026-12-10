# Environment for GPU jobs; source it from run scripts.
#
# Sets PY (node-local venv; override with VENV=<dir>), HF_HOME (override with
# HF_HOME_OVERRIDE=<dir>; models must already be downloaded there), and CUDA_HOME. SGLang initializes
# DeepGEMM's JIT at startup, which needs nvcc >= 12.9; if the system toolkit is
# older (e.g. CUDA 12.4), use the nvcc the venv ships with. Its compiler
# packages must match the runtime headers torch pins (13.0), so pin nvidia-cuda-nvcc,
# nvidia-cuda-crt and nvidia-nvvm to 13.0.* in the venv.
# glibc 2.43 or newer declares rsqrt/rsqrtf noexcept, which CUDA 13.0's headers do not, so
# SGLang's JIT rope kernel fails to build. The fix is CUDA 13.1's version of these two
# declarations in the venv's include/crt/math_functions.h (reinstalling nvidia-cuda-crt drops
# it). LD_LIBRARY_PATH lets --enable-memory-saver's preloaded hook find libcudart.so.13.

VENV=${VENV:-/scratch/$USER/venvs/2430-project}
PY=$VENV/bin/python
export HF_HOME=${HF_HOME_OVERRIDE:-/scratch/$USER/hf} HF_HUB_OFFLINE=1
export PATH=$VENV/bin:$PATH  # JIT builders (FlashInfer) call ninja from the venv

_sys_nvcc_ok() {
    local v
    v=$(/usr/local/cuda/bin/nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
    [[ -n "$v" ]] && read -r major minor <<<"$v" && ((major > 12 || (major == 12 && minor >= 9)))
}
_venv_cuda=$($PY -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], "cu13"))' 2>/dev/null)
if ! _sys_nvcc_ok && [[ -x "$_venv_cuda/bin/nvcc" ]]; then
    export CUDA_HOME=$_venv_cuda PATH=$_venv_cuda/bin:$PATH
    # JIT builds link with -lcudart; the pip runtime only ships libcudart.so.13.
    [[ -e $_venv_cuda/lib/libcudart.so ]] || ln -s libcudart.so.13 "$_venv_cuda/lib/libcudart.so"
    [[ -e $_venv_cuda/lib64 ]] || ln -s lib "$_venv_cuda/lib64"
    export LIBRARY_PATH=$_venv_cuda/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
    export LD_LIBRARY_PATH=$_venv_cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
