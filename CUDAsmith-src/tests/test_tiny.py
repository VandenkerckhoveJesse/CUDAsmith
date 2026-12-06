#!/usr/bin/env python3
"""Check tiny source; optionally compare CUDA execution and optimized PTX."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile


GUARD = re.compile(r"\bif\s*\(([^{}]*emi_input\[0\][^{}]*<[^{}]*emi_input\[1\][^{}]*)\)\s*\{([^{}]*)\}")
UNPRUNED = ["--emi", "1", "--emi_p_leaf", "0", "--emi_p_compound", "0", "--emi_p_lift", "0"]


def run(command, **kwargs):
    result = subprocess.run([str(x) for x in command], capture_output=True, text=True,
                            timeout=120, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{command}:\n{result.stdout}{result.stderr}")
    return result


def generate(binary, directory, seed, flags):
    path = directory / "case.cu"
    run([binary, "--seed", seed, *flags, "-o", path], cwd=directory)
    return path.read_text()


def shape(source):
    assert len(source.splitlines()) <= 50
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    assert len(re.findall(r"\b__global__\b", code)) == 1
    assert re.search(r'extern "C" __global__ void entry\(\s*long \*result', code)
    assert not re.search(r"\b(__device__|func_\d+|for|while|do|return)\b", code)
    assert "transparent_crc(" in code and "result[get_linear_global_id()]" in code
    assert " -g 1,1,1 -l 1,1,1" in source
    state = re.search(r"struct\s+\w+\s*\{([^{}]*)\}", code)[1]
    assert 1 <= len(re.findall(r"\bg_\d+\b", state)) <= 2
    assert not re.search(r"\bl_\d+\b", code)


def outside_region(source):
    match = GUARD.search(source)
    assert match, "No EMI guard reading the input buffer"
    return source[:match.start(2)] + source[match.end(2):]


def entry_instructions(ptx):
    entry = re.search(r"\.visible\s+\.entry\s+entry\s*\(", ptx)
    assert entry
    start = ptx.index("{", entry.end())
    depth = 1
    end = start + 1
    while depth:
        depth += (ptx[end] == "{") - (ptx[end] == "}")
        end += 1
    return re.sub(r"//[^\n]*|\s+", "", ptx[start:end])


def cuda_checks(nvcc, directory, root, pairs, execute):
    changed_ptx = False
    parts = ['#include <cstdio>', '#include "CUDA.h"']
    checks = [
        '#define OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { '
        'printf("%s\\n", cudaGetErrorString(e)); return 1; } } while (0)',
        'int main() { long *result; int *input; long values[2]; int host[1024]; bool changed = false;',
        'OK(cudaMalloc((void**)&result, 2 * sizeof(long)));',
        'OK(cudaMalloc((void**)&input, sizeof(host)));',
    ]
    for seed, original, pruned in pairs:
        bodies = []
        for label, source in [("original", original), ("pruned", pruned)]:
            path = directory / "case.cu"  # Same filename prevents metadata-only differences.
            path.write_text(source)
            ptx = directory / "case.ptx"
            run([nvcc, "-std=c++11", "-O2", "-arch=sm_86", "-I", root,
                 "-ptx", path, "-o", ptx])
            bodies.append(entry_instructions(ptx.read_text()))
            source = source.replace('#include "CUDA.h"', '').replace(
                'void entry(', f'void entry_{seed}_{label}(')
            parts.append(f"namespace case_{seed}_{label} {{\n{source}\n}}")
        changed_ptx |= bodies[0] != bodies[1]
        # Compare actual checksum outputs; no replacement evaluator or oracle.
        for ordering in ["descending", "ascending"]:
            init = "1024 - i" if ordering == "descending" else "i"
            checks.extend([
                f"for (int i = 0; i < 1024; ++i) host[i] = {init};",
                "OK(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));",
                "OK(cudaMemset(result, 0xa5, sizeof(long)));",
                "OK(cudaMemset(result + 1, 0x5a, sizeof(long)));",
                f"case_{seed}_original::entry_{seed}_original<<<1, 1>>>(result, input);",
                "OK(cudaGetLastError());",
                f"case_{seed}_pruned::entry_{seed}_pruned<<<1, 1>>>(result + 1, input);",
                "OK(cudaGetLastError());",
                "OK(cudaMemcpy(values, result, sizeof(values), cudaMemcpyDeviceToHost));",
            ])
            if ordering == "descending":
                checks.append(f'if (values[0] != values[1]) {{ printf("seed {seed}: dead-region mismatch\\n"); return 1; }}')
            else:
                checks.append("changed |= values[0] != values[1];")
    assert changed_ptx, "No representative mutation changed PTX instructions"
    checks.extend([
        'if (!changed) { puts("No representative EMI body affected output with a true guard"); return 1; }',
        'OK(cudaFree(input)); OK(cudaFree(result)); return 0; }',
    ])
    path = directory / "cases.cu"
    path.write_text("\n".join(parts + (checks if execute else [])))
    target = directory / ("cases" if execute else "cases.o")
    run([nvcc, "-std=c++11", "-O2", "-arch=sm_86", "-I", root,
         *([] if execute else ["-c"]), path, "-o", target])
    if execute:
        run([target])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    parser.add_argument("--baseline", type=Path, help="Pre-change generator for legacy output comparison")
    parser.add_argument("--nvcc", help="Also compile sm_86 cases and require a PTX mutation")
    parser.add_argument("--run-cuda", action="store_true", help="Also execute checksum comparisons on a GPU")
    args = parser.parse_args()
    if args.run_cuda and not args.nvcc:
        parser.error("--run-cuda requires --nvcc")
    binary = args.generator.resolve()
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="cudasmith-tiny-") as temp:
        directory = Path(temp)
        pairs = []
        for seed in sorted(set(range(32)) | {1, 3, 4, 65535, 4294967295}):
            original = generate(binary, directory, seed, ["--tiny", *UNPRUNED])
            assert original == generate(binary, directory, seed, ["--tiny", *UNPRUNED])
            pruned = generate(binary, directory, seed, ["--tiny", "--emi", "1", "--emi_p_leaf", "100"])
            assert pruned == generate(binary, directory, seed, ["--tiny", "--emi", "1", "--emi_p_leaf", "100"])
            shape(original)
            shape(pruned)
            assert GUARD.search(original)[2].strip(), "Empty unpruned EMI body"
            assert not GUARD.search(pruned)[2].strip(), "Full leaf pruning did not remove the body"
            assert outside_region(original) == outside_region(pruned)
            default = generate(binary, directory, seed, ["--tiny", "--emi", "1"])
            shape(default)
            assert default == generate(binary, directory, seed, ["--tiny", "--emi", "1"])
            base = generate(binary, directory, seed, ["--tiny", "--emi", "0"])
            shape(base)
            assert "int *emi_input" in base and not GUARD.search(base)
            shape(generate(binary, directory, seed, ["--tiny"]))
            assert original == generate(binary, directory, seed, ["--small", "--tiny", *UNPRUNED])
            pairs.append((seed, original, pruned))
            print(f"seed {seed}: {len(original.splitlines())} unpruned / {len(pruned.splitlines())} pruned lines; 1 kernel, 0 helpers")
        if args.baseline:
            for seed in [1, 3, 4]:
                for flags in [["--small"], ["--small", "--emi", "1"], ["--small", "--emi", "0"]]:
                    assert generate(binary, directory, seed, flags) == generate(args.baseline.resolve(), directory, seed, flags)
            print("PASS: legacy outputs unchanged")
        for flags in [["--atomics"], ["--emi_p_leaf", "101"],
                      ["-o", directory / "missing" / "case.cu"]]:
            result = subprocess.run([str(x) for x in [binary, "--tiny", *flags]],
                                    cwd=directory, capture_output=True, text=True, timeout=120)
            assert result.returncode != 0 and result.stdout + result.stderr, flags
        print("PASS: tiny source limits, mandatory EMI, pruning isolation, and determinism")
        if args.nvcc:
            cuda_checks(args.nvcc, directory, root, pairs, args.run_cuda)
            print("PASS: sm_86 -O2 compilation and distinct PTX" + ("; GPU checksums and true guards verified" if args.run_cuda else ""))
        else:
            print("SKIP: CUDA compilation, PTX, and execution (use --nvcc nvcc [--run-cuda])")


if __name__ == "__main__":
    main()
