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

## Tiny preset

```bash
./CUDASmith --tiny --seed 4 --emi 1 \
  --emi_p_leaf 0 --emi_p_compound 0 --emi_p_lift 0 -o tiny.cu
./CUDASmith --tiny --seed 4 --emi 1 --emi_p_leaf 100 -o tiny-pruned.cu
```

Tiny mode uses the existing random assignment generator, EMI controller/pruner,
state initialization, and checksum output. It generates one scalar assignment
with a leaf expression and at most two scalar state variables. There are no
loops or nested conditionals. With `--emi 1`, the assignment is always generated
inside a tracked EMI guard, with a nonempty body before pruning. Existing
pruning probabilities apply; `--emi 0` omits the region as before.

To eliminate generated device helpers, the normal `func_1` AST is made void and
its body is emitted inside `entry` through `Block::Output`. Its declarations and
device definition are omitted. Initialization, the state struct, checksum calls,
and kernel arguments are retained. Unused divergence macros are omitted in tiny
output. Existing functions supplied by `CUDA.h` are unchanged.

Every successful tiny output contains exactly one kernel, `entry`, no generated
device helpers, and at most **50 complete source lines**, including comments and
blank lines. The complete file is buffered and checked before it is written.
Generation makes one attempt and exits with an explicit error on invalid or
oversized output; it never truncates source. Other CUDA feature flags requiring
additional state or control flow are rejected with `--tiny`. `--small` can be
combined with `--tiny`; the tiny limits take precedence.

The existing guard compares `emi_input[0] < emi_input[1]`. Descending integers,
for example `emi_input[i] = 1024 - i`, make it false. Ascending inputs make it
true. Tiny launch dimensions remain in the usual header and are fixed at one
block with one thread. The `result` and `emi_input` argument contract is unchanged.

The following optional check covers seeds 1, 3, 4, every seed from 0 through 31,
and two larger seeds. It prints complete file line/function counts and checks
mandatory EMI, pruning isolation, and reproducibility. CUDA checks compile at
`-O2 -arch=sm_86`, compare actual original/pruned checksums for descending inputs,
require a representative output change for ascending inputs, and compare PTX
instructions. No expected-result evaluator is used.

```bash
python3 CUDAsmith-src/tests/test_tiny.py CUDAsmith-src/build/CUDASmith
# Add --baseline /path/to/old/CUDASmith to compare existing modes byte for byte.
python3 CUDAsmith-src/tests/test_tiny.py CUDAsmith-src/build/CUDASmith \
  --nvcc nvcc --run-cuda
```

These checks have not been run for this revision, per the no-compilation/no-
execution instruction. Actual per-seed line counts, NVCC compilation, runtime
EMI equivalence, and PTX differences remain unverified.
