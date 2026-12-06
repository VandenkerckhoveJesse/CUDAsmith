#!/usr/bin/env python3
"""Integration checks for --tiny. No Python packages or CUDA required by default."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


REGION = re.compile(
    r"    // EMI region 0 begin[^\n]*\n(.*?)    // EMI region 0 end\n", re.S
)
UNPRUNED = ["--emi_p_leaf", "0", "--emi_p_compound", "0", "--emi_p_lift", "0"]


def run(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{command} failed:\n{result.stdout}{result.stderr}")
    return result


def generate(generator, directory, seed, flags):
    path = directory / "tiny.cu"
    run([str(generator), "--seed", str(seed), "--tiny", *flags, "-o", str(path)], cwd=directory)
    return path.read_text()


def expected(source):
    return int(re.search(r"// Expected result\[0\]: (\d+)", source)[1])


def check_shape(source, emi, guard):
    assert len(source.splitlines()) <= 50
    assert source.count('__global__ void entry(') == 1
    code = re.sub(r"//[^\n]*", "", source)
    assert not re.search(r"\b(for|while|do|struct|union|__device__|crc64_context)\b", code)
    assert "#include" not in source
    signature = "long* result, int* emi_input" if emi else "long* result"
    assert f'extern "C" __global__ void entry({signature}) {{' in source
    assert source.count("if (") == int(guard)
    body = source.split(f"void entry({signature}) {{\n", 1)[1]
    depth = 1
    declarations = updates = stores = 0
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("//"):
            continue
        if re.fullmatch(r"long value = \d+L;", line):
            declarations += 1
        elif re.fullmatch(r"value [*+^]= [1-9]L;", line):
            updates += 1
        elif line == "result[0] = value;":
            stores += 1
        else:
            assert line in ("if (emi_input[0] < emi_input[1]) {", "}"), line
        depth += line.count("{") - line.count("}")
        assert 0 <= depth <= 2
    assert depth == 0
    assert declarations == stores == 1
    assert 2 <= updates <= 7
    if emi:
        assert "{1024, 1023}" in source
        assert REGION.search(source)


def host_harness(cases):
    parts = ["#include <cstdio>\n#define __global__\n"]
    checks = ["int main() {", "long result;", "int emi_input[2] = {1024, 1023};"]
    for index, (source, emi) in enumerate(cases):
        name = f"entry_{index}"
        parts.append(source.replace("void entry(", f"void {name}("))
        args = "&result, emi_input" if emi else "&result"
        checks.extend([
            "result = -1;",
            f"{name}({args});",
            f'if (result != {expected(source)}L) {{ '
            f'printf("case {index}: %ld\\n", result); return 1; }}',
        ])
    # An ascending input makes the guard TRUE. Check the unpruned mutation is
    # observable then, so equivalence cannot pass just because EMI is ineffective.
    original, pruned = 0, 1
    checks.extend([
        "emi_input[0] = 1023; emi_input[1] = 1024;",
        f"entry_{original}(&result, emi_input);",
        "long changed = result;",
        f"entry_{pruned}(&result, emi_input);",
        'if (changed == result) { puts("EMI mutation had no effect"); return 1; }',
        "return 0;", "}",
    ])
    return "\n".join(parts + checks)


def check_cuda(nvcc, directory, cases, run_cuda):
    # Reuse the same input path to avoid filename-only differences in PTX.
    # Inspect entry instructions, excluding module metadata and source comments.
    ptx_bodies = []
    for source, _ in cases[:2]:
        path = directory / "tiny.cu"
        path.write_text(source)
        ptx = directory / "tiny.ptx"
        run([nvcc, "-std=c++11", "-O2", "-arch=sm_86", "-ptx", str(path), "-o", str(ptx)])
        entry = ptx.read_text().split(".visible .entry entry(", 1)[1]
        instructions = entry[entry.index("{") + 1:entry.rindex("}")]
        ptx_bodies.append(re.sub(r"//[^\n]*|\s+", "", instructions))
    assert ptx_bodies[0] != ptx_bodies[1], "Pruning did not change PTX instructions"

    # Compile every representative variant with normal optimization, without
    # depending on the legacy CUDA.h or launcher.
    parts = ['#include <cuda_runtime.h>', '#include <cstdio>']
    for index, (source, _) in enumerate(cases):
        parts.append(source.replace("void entry(", f"void entry_{index}("))
    if run_cuda:
        parts.append('#define CUDA_OK(call) do { cudaError_t e = (call); '
                     'if (e != cudaSuccess) { printf("%s\\n", cudaGetErrorString(e)); '
                     'return 1; } } while (0)')
        parts.extend([
            "int main() {", "long *device_result; int *device_input;",
            "int input[2] = {1024, 1023}; long result;",
            "CUDA_OK(cudaMalloc((void**)&device_result, sizeof(long)));",
            "CUDA_OK(cudaMalloc((void**)&device_input, sizeof(input)));",
            "CUDA_OK(cudaMemcpy(device_input, input, sizeof(input), cudaMemcpyHostToDevice));",
        ])
        for index, (source, emi) in enumerate(cases):
            args = "device_result, device_input" if emi else "device_result"
            parts.extend([
                "CUDA_OK(cudaMemset(device_result, 0xff, sizeof(long)));",
                f"entry_{index}<<<1, 1>>>({args});",
                "CUDA_OK(cudaGetLastError());",
                "CUDA_OK(cudaMemcpy(&result, device_result, sizeof(long), cudaMemcpyDeviceToHost));",
                f'if (result != {expected(source)}L) {{ printf("case {index}: %ld\\n", result); return 1; }}',
            ])
        parts.extend([
            "CUDA_OK(cudaFree(device_result)); CUDA_OK(cudaFree(device_input));",
            "return 0;", "}",
        ])
    path = directory / "cuda_cases.cu"
    path.write_text("\n".join(parts))
    target = directory / ("cuda_cases" if run_cuda else "cuda_cases.o")
    run([nvcc, "-std=c++11", "-O2", "-arch=sm_86", *([] if run_cuda else ["-c"]),
         str(path), "-o", str(target)])
    if run_cuda:
        run([str(target)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--nvcc", help="Also compile sm_86 cases and require a PTX mutation")
    parser.add_argument("--run-cuda", action="store_true", help="Also execute all cases on a CUDA GPU")
    args = parser.parse_args()
    assert args.seeds > 0
    if args.run_cuda and not args.nvcc:
        parser.error("--run-cuda requires --nvcc")
    generator = args.generator.resolve()
    with tempfile.TemporaryDirectory(prefix="cudasmith-tiny-test-") as temp:
        directory = Path(temp)
        cases = []
        max_lines = 0
        seeds = list(range(args.seeds)) + [1024, 65535, 4294967295]
        for seed in seeds:
            original = generate(generator, directory, seed, ["--emi", "1", *UNPRUNED])
            assert original == generate(generator, directory, seed, ["--emi", "1", *UNPRUNED])
            check_shape(original, emi=True, guard=True)
            leaves = REGION.search(original)[1].count("value +=")
            assert 1 <= leaves <= 3
            outside = REGION.sub("", original)
            variants = [original]
            for flags in (
                ["--emi", "1", "--emi_p_leaf", "100"],
                ["--emi", "1"],
                ["--emi", "1", "--emi_p_leaf", "50"],
                ["--emi", "0"],
                ["--emi", "1", "--emi_p_leaf", "0", "--emi_p_compound", "100", "--emi_p_lift", "100"],
            ):
                variant = generate(generator, directory, seed, flags)
                assert REGION.sub("", variant) == outside
                check_shape(variant, emi=True, guard=flags[1] == "1")
                variants.append(variant)
            assert "value +=" not in REGION.search(variants[1])[1]
            assert variants[-1] == original  # No nested compounds to delete/lift.
            assert original == generate(generator, directory, seed, ["--small", "--emi", "1", *UNPRUNED])
            for source in variants:
                cases.append((source, True))
                max_lines = max(max_lines, len(source.splitlines()))
            plain = generate(generator, directory, seed, [])
            check_shape(plain, emi=False, guard=False)
            assert "emi_input" not in plain
            assert expected(plain) == expected(original)
            cases.append((plain, False))

        invalid_flags = [["--emi_p_leaf", "101"], ["--emi_p_compound", "101"],
                         ["--emi_p_lift", "101"], ["--emi_p_leaf", "-1"]]
        invalid_flags += [[flag] for flag in (
            "--atomics", "--atomic_reductions", "--barriers", "--divergence", "--embedded",
            "--fake_divergence", "--group_divergence", "--inter_thread_comm", "--message_passing",
            "--track_divergence", "--vectors",
        )]
        invalid_flags += [["--TG", "1"], ["-o", str(directory / "missing" / "tiny.cu")]]
        for flags in invalid_flags:
            result = subprocess.run([str(generator), "--tiny", *flags], cwd=directory,
                                    capture_output=True, text=True)
            assert result.returncode != 0, flags

        host_source = directory / "host.cpp"
        host_source.write_text(host_harness(cases))
        host_binary = directory / "host"
        run([args.cxx, "-std=c++11", "-O2", "-Wall", "-Wextra", str(host_source), "-o", str(host_binary)])
        run([str(host_binary)])
        print(f"PASS: {len(seeds)} seeds, {len(cases)} compiled/executed host cases; max {max_lines} lines")
        if args.nvcc:
            nvcc = shutil.which(args.nvcc)
            assert nvcc, f"NVCC not found: {args.nvcc}"
            check_cuda(nvcc, directory, cases, args.run_cuda)
            print("PASS: sm_86 -O2 compilation and distinct original/pruned PTX"
                  + ("; GPU results match" if args.run_cuda else ""))
        else:
            print("SKIP: NVCC/PTX/GPU checks (use --nvcc nvcc [--run-cuda])")


if __name__ == "__main__":
    main()
