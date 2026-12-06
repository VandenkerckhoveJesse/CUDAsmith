# CUDAsmith
A CUDA compiler fuzzer

CUDAsmith is a fuzzing framework for CUDA compilers. It can randomly generate deterministic and valid CUDA kernel code with several different strategies. Moreover, it adopts random differential testing and EMI testing techniques to solve the test oracle problems of CUDA compiler testing. CUDAsmith is an adaptation of the Csmith and CLsmith to the context of CUDA Compiler fuzzing.

For technical descriptions, please refer to our work:

Bo Jiang, Xiaoyan Wang, W.K. Chan, T.H. Tse, Na Li and Yongfeng Yin. "CUDAsmith: A Fuzzer for CUDA Compilers." to appear in Proceedings of the 44nd IEEE International Conference on Computer Software and Applications (COMPSAC 2020), IEEE Computer Society, Los Alamitos, CA (2020).

http://jiangbo.buaa.edu.cn/compsac20-CUDAsmith.pdf 

The current generator of CUDA kernel is built and tested for Ubuntu 16.04.2. 

Please Contract Dr. Bo Jiang if you have any suggestions. (gongbell@gmail.com)

To Build the CUDASmith generator from source code, please do it as follows at the terminal:

1. run ‘cd CUDAsmith-src’

2. run ‘mkdir build’

3. run ‘cd build’

4. In build dir , run ‘cmake ..’

5. Then run “make” 

And CUDAsmith will be generated.


The genkernel.sh is a script to generate 100 CUDA kernel in ALL mode.

The generator has many features for generating interesting CUDA programs. The generator is used as follows:
./CUDASmith [--seed <seed>] [flags]
  
There are six modes. The following explains the flags every mode needs when generate the cases.

- BASIC mode: Uses ‘--fake_divergence’ and ‘--group_divergence’ flags

- VECTOR mode: Uses ‘--fake_divergence  --group_divergence --vectors’

- BARRIER	mode: Uses ‘--fake_divergence --group_divergence --vectors --inter_thread_comm’

- ATOMIC mode: Uses ‘--fake_divergence –group_divergence --vectors --atomics’

- ATOMIC REDUCTION mode: Uses ‘--fake_divergence --group_divergence --vectors --atomic_reductons’

- ALL mode: Uses ‘ --fake_divergence --group_divergence --vectors --inter_thread_comm --atomics –atomic_reductions’


Generating the EMI case

-	tg mode

For tg mode , we choose the ALL mode to inject the true guard.

Uses ‘--fake_divergence --group_divergence --vectors --inter_thread_comm -- atomics --atomic_reductions --TG 1’ to generate the tg cases,

Uses ‘--fake_divergence --group_divergence --vectors --inter_thread_comm -- atomics --atomic_reductions --TG 0’ to generate the tg_off cases, these cases are the base cases which have no true guard.


-	fcb mode

For fcb mode, we alse choose the ALL mode to construct false block

Uses ‘--fake_divergence --group_divergence --vectors --inter_thread_comm --atomics --atomic_reductions --emi 1’ to generate fcb cases

Uses ‘--fake_divergence --group_divergence --vectors --inter_thread_comm -- atomics --atomic_reductions --emi 0’ to generate the fcb_off cases, these cases are the base cases which have no false code block.

## Readable kernels with `--tiny`

Rebuild from source to use `--tiny` (the checked-in binary is unchanged):

```bash
# Unpruned case: disable the existing default EMI pruning.
CUDAsmith-src/build/CUDASmith --seed 1 --tiny --emi 1 \
  --emi_p_leaf 0 --emi_p_compound 0 --emi_p_lift 0 -o tiny.cu
# Same seed, all dead statements pruned; --emi 0 omits the entire guard.
CUDAsmith-src/build/CUDASmith --seed 1 --tiny --emi 1 \
  --emi_p_leaf 100 -o tiny-pruned.cu
nvcc -std=c++11 -O2 -arch=sm_86 -ptx tiny.cu -o tiny.ptx
```

Tiny cases contain exactly one `extern "C" __global__ void entry`, no generated
device helpers, and at most **24 complete source lines**, including comments and
blank lines (within the 50-line limit). There is one scalar `long` local, at most
four live updates, three EMI updates, and one direct output store. Expressions
use a single `+=`, `*=`, or `^=` with small positive constants. There are no
structs, unions, local arrays, pointer chains, loops, nested conditionals,
barriers, or state hashing. Arithmetic is bounded even when the EMI guard is true.

Every source includes the launch, input initialization, and expected result:

- Launch **one block with one thread**, `entry<<<1, 1>>>`.
- `result`: one Linux 64-bit `long` (8 bytes), with no initialization needed.
- With `--emi 1` or `--emi 0`, `emi_input`: at least two 32-bit integers, copied
  to the GPU as `{1024, 1023}`, i.e. `emi_input[i] = 1024 - i` for `i = 0, 1`.
  The guard `emi_input[0] < emi_input[1]` is false. Ascending inputs make it true.
- Without `--emi`, the signature is `entry(long* result)`.

Copy the single output back after completion. Seed 1 yields `result[0] == 163`
for the documented inputs in original and pruned cases. No project headers are
needed to compile the generated source.

`// EMI region 0 begin/end` markers surround the mutation region. `--emi 1`
always generates one guard with one to three statements before pruning.
`--emi_p_leaf N` removes each statement with N percent probability (default 10);
0 retains all, and 100 leaves an empty guard. `--emi_p_compound` and `--emi_p_lift`
are accepted but have no applicable nested compounds in tiny cases. `--emi 0`
omits the guard, retaining the EMI argument. All lines outside the markers stay
identical for the same seed across pruning settings and `--emi 0`.

`--tiny` takes precedence over `--small` and rejects other CUDA feature flags,
including `--TG`, that require a different grammar or launch. `--no-safe_math`
is accepted; tiny arithmetic needs no wrappers. Generation without `--tiny`
is unchanged.

The regression script checks 103 seeds, deterministic output, the 50-line and
feature limits, unchanged live code, and equivalence by compiling and executing
variants as host C++ (Python 3 and a C++11 compiler required):

```bash
python3 CUDAsmith-src/tests/test_tiny.py CUDAsmith-src/build/CUDASmith
# Also compile for sm_86 at -O2, check distinct original/pruned PTX instructions,
# and run all variants on a CUDA GPU (omit --run-cuda for compilation only):
python3 CUDAsmith-src/tests/test_tiny.py CUDAsmith-src/build/CUDASmith \
  --nvcc nvcc --run-cuda
```

CUDA compilation and execution checks are reported as skipped unless requested.
