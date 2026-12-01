"""Build openfold's `attn_core_inplace_cuda` extension as the CPU stub, into the clone root.

openfold/utils/kernel/attention_core.py imports `attn_core_inplace_cuda` unconditionally at
module scope, so `openfold.model.model` cannot import without it. openfold's setup.py builds
the real CUDA kernel when `torch.utils.cpp_extension.CUDA_HOME` is set, and otherwise a
CppExtension from softmax_cuda.cpp + softmax_cuda_stub.cpp whose functions raise "not
implemented on CPU". This builds that second branch directly, because CUDA_HOME falls back to
/usr/local/cuda whenever that directory exists, and the CUDA branch fails when nvcc's major
version differs from torch's. The kernel is only reached with use_memory_efficient_kernel=True,
which is off by default.

The .so lands in bindcraft/openfold, which openfold-clone.pth already puts on the path.
"""

from pathlib import Path
import shutil
import tempfile

from setuptools import Distribution
from torch.utils.cpp_extension import BuildExtension, CppExtension

CLONE = Path(__file__).resolve().parent.parent / "bindcraft" / "openfold"
CSRC = CLONE / "openfold" / "utils" / "kernel" / "csrc"


def main() -> None:
    extension = CppExtension(
        name="attn_core_inplace_cuda",
        sources=[str(CSRC / "softmax_cuda.cpp"), str(CSRC / "softmax_cuda_stub.cpp")],
        extra_compile_args={"cxx": ["-O3"]},
    )
    with tempfile.TemporaryDirectory() as build:
        dist = Distribution({"name": "attn_core_inplace_cuda", "ext_modules": [extension]})
        command = BuildExtension(dist, use_ninja=False)
        command.build_temp = str(Path(build) / "temp")
        command.build_lib = str(Path(build) / "lib")
        command.ensure_finalized()
        command.run()
        for built in command.get_outputs():
            target = CLONE / Path(built).name
            shutil.copy2(built, target)
            print(target)


if __name__ == "__main__":
    main()
