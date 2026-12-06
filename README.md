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
./CUDASmith --tiny --seed 1 --emi 1 -o tiny.cu
```

`--tiny` uses the ordinary generator, emitter, initialization, checksum, and EMI
paths. It overrides `--small` with `max_funcs(1)`, `max_block_size(2)`,
`max_blk_depth(1)`, and `max_expr_depth(2)`. Parameters are restricted, and random
arrays, pointers, structs, unions, gotos, embedded assignments, and comma
expressions are disabled. Scalar variable counts are reduced indirectly by these
limits; the existing generator has no direct scalar-variable count option.

`max_funcs(1)` produces **one generated device function plus the single entry
kernel**, not a kernel-only program. The emitter still creates its global-state
struct and pointer, initialization, and checksum code. Fifty lines is a target,
not a guaranteed limit. Removing the helper or enforcing a strict line budget
would require changes beyond generation settings. Other CUDA feature flags can
add their usual code and buffers.

EMI insertion and pruning are unchanged, including the possibility of no EMI
guard for a particular seed. Set `--emi_p_leaf 0 --emi_p_compound 0 --emi_p_lift 0`
for an unpruned case, and vary the existing pruning options with the same seed
for variants. Equivalence requires inputs that make the existing guards false.

Representative output line counts and runtime validation have not been measured
for this revision: compilation and execution remain disabled at the user's
request. The source-level function count is one kernel plus one device function
for seeds 1, 2, and 42; line counts, reproducibility, CUDA compilation, and runtime
EMI equivalence remain unverified. Earlier measurements from the separate tiny
emitter do not apply to this preset.
