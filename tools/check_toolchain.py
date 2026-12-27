"""Assemble all examples for both targets and build NVCC references. Never load a GPU driver."""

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
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONPATH"] = str(ROOT)
    for var in ("FTLC", "PTXAS"):
        if var in os.environ and Path(os.environ[var]).is_file():
            os.environ[var] = str(Path(os.environ[var]).resolve())
    nvcc = shutil.which(args.nvcc)
    if not nvcc:
        raise ValueError("set NVCC or add nvcc to PATH")
    files = sorted((ROOT / "examples").glob("*.cu"))
    if not files:
        raise ValueError("no examples")
    args.out.mkdir(parents=True)
    with (args.out / "build.jsonl").open("x") as log, tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for arch in ("sm_86", "sm_89"):
            for source in files:
                shutil.copyfile(source, work / source.name)
                output = args.out / arch / source.stem
                output.mkdir(parents=True)
                flag = "-arch=" + arch
                commands = {
                    "ftlc": [sys.executable, "-B", "-m", "ftlc_cuda", source.name, flag, "-O3", "-v"],
                    "nvcc": [str(Path(nvcc).resolve()), "-std=c++20", "--cubin", "--fmad=false",
                             flag, "-Xptxas=-v", source.name],
                }
                if source.stem == "optional_bias":
                    commands["guarded"] = commands["ftlc"] + [
                        "--specialize-zero", "affine.bias", "--specialize-zero", "affine.clamp"]
                for key, command in commands.items():
                    result = build(key, [*command, "-o", f"{key}.cubin"], work, output)
                    print(json.dumps(dict(kernel_file=source.name, arch=arch, tool=key, **result)),
                          file=log, flush=True)
                print(arch, source.name, *commands, flush=True)


if __name__ == "__main__":
    main()
