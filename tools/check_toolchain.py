"""Assemble all examples for requested targets and build NVCC references. Never load a GPU driver."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def build(key, command, work, output):
    begin = perf_counter()
    proc = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = perf_counter() - begin
    (output / f"{key}.log").write_bytes(proc.stdout)
    if proc.returncode:
        raise RuntimeError(f"{key} failed, see {output / (key + '.log')}")
    image = work / f"{key}.cubin"
    binary = image.read_bytes()
    if not binary.startswith(b"\x7fELF") or elapsed <= 0:
        raise ValueError(f"invalid build for {key}")
    shutil.copyfile(image, output / image.name)
    return dict(seconds=elapsed, sha256=sha256(binary).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="fresh directory for logs and cubins")
    parser.add_argument("--nvcc", default=os.getenv("NVCC", "nvcc"))
    sys.path.insert(0, str(ROOT))
    from ftlc_cuda.backend import ARCHITECTURES
    parser.add_argument("--arch", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--unroll", type=int, help="override counted loop width for an ablation")
    parser.add_argument("--cooperative", action="store_true", help="enable cooperative schedules in FTLC")
    parser.add_argument("--nvcc-guard", action="store_true", help="also version NVCC PTX for affine")
    parser.add_argument("--sources", nargs="+", help="restrict to the given example stems")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONPATH"] = str(ROOT)
    for var in ("FTLC", "PTXAS"):
        if var in os.environ and Path(os.environ[var]).is_file():
            os.environ[var] = str(Path(os.environ[var]).resolve())
    nvcc = shutil.which(args.nvcc)
    if not nvcc:
        raise ValueError("set NVCC or add nvcc to PATH")
    examples = ROOT / "examples"
    files = sorted(examples.glob("*.cu")) + sorted((examples / "extra").glob("*.cu"))
    if args.sources:
        files = [f for f in files if f.stem in args.sources]
        if len(files) != len(args.sources):
            raise ValueError("unknown or duplicate example")
    if not files:
        raise ValueError("no examples")
    args.out.mkdir(parents=True)
    with (args.out / "build.jsonl").open("x") as log, tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for arch in args.arch:
            for source in files:
                shutil.copyfile(source, work / source.name)
                module = source.relative_to(examples)
                output = args.out / arch / module.with_suffix("")
                output.mkdir(parents=True)
                flag = "-arch=" + arch
                commands = {
                    "ftlc": [sys.executable, "-B", "-m", "ftlc_cuda", source.name, flag, "-O3", "-v"],
                    "nvcc": [str(Path(nvcc).resolve()), "-std=c++20", "--cubin", "--fmad=false",
                             flag, "-Xptxas=-v", source.name],
                }
                if args.cooperative:
                    commands["ftlc"].append("--cooperative")
                if args.unroll is not None:
                    commands["ftlc"].extend(["--unroll", str(args.unroll)])
                if source.stem == "optional_bias":
                    commands["guarded"] = commands["ftlc"] + [
                        "--specialize-zero", "affine.bias", "--specialize-zero", "affine.clamp"]
                commands["stock"] = [arg for arg in commands["nvcc"] if arg != "--fmad=false"]
                if args.nvcc_guard and source.stem == "optional_bias":
                    ptx = work / "stock.ptx"
                    subprocess.run([nvcc, "-std=c++20", "--ptx", flag, source.name, "-o", ptx.name],
                                   cwd=work, check=True)
                    shutil.copyfile(ptx, output / ptx.name)
                    commands["nvguard"] = [sys.executable, "-B", "-m", "ftlc_cuda", ptx.name, flag, "-v",
                                           "--optimize-ptx", "--specialize-zero", "affine.2",
                                           "--specialize-zero", "affine.4"]
                for key, command in commands.items():
                    result = build(key, [*command, "-o", f"{key}.cubin"], work, output)
                    print(json.dumps(dict(kernel_file=module.as_posix(), arch=arch, tool=key,
                                          source_sha256=sha256(source.read_bytes()).hexdigest(),
                                          options=command[1:], **result)),
                          file=log, flush=True)
                print(arch, source.name, *commands, flush=True)


if __name__ == "__main__":
    main()
