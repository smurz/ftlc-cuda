"""Compile device-only CUDA source through FTLC text IR and optionally NVIDIA ptxas."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from .backend import ARCHITECTURES, translate
from .source import adapt, parse

# The text IR is tied to this Linux x86-64 release, including its spelling of memory operations.
FTLC_SHA256 = "35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c"


def executable(name):
    path = shutil.which(name)
    if not path:
        raise ValueError(f"cannot find executable {name}")
    return Path(path).resolve()


def frontend(kernels, ftlc, work):
    # Validate the exact bytes we execute. A copied compiler also works with read-only WSL mounts.
    compiler = work / "ftlc"
    path = Path(ftlc)
    shutil.copyfile(path if path.is_file() else executable(ftlc), compiler)
    if sha256(compiler.read_bytes()).hexdigest() != FTLC_SHA256:
        raise ValueError("expected the FTLC 0.4.26 Linux x64 release")
    compiler.chmod(0o700)
    (work / "device.cpp").write_text(adapt(kernels), encoding="utf-8")
    return subprocess.check_output([compiler, "--emit-ir", "-O3", "-std=c++20", "device.cpp"],
                                   cwd=work, text=True)


def publish(output, data):
    # Leave an existing output intact on compilation failure.
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def compile_file(args):
    if args.source.resolve() == args.output.resolve():
        raise ValueError("output would overwrite the source")
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    kernels = parse(args.source.read_text(encoding="utf-8-sig"))
    with tempfile.TemporaryDirectory(prefix="ftlc-cuda-") as temp:
        work = Path(temp)
        ir = frontend(kernels, args.ftlc, work)
        front = perf_counter()
        if args.keep:
            shutil.copyfile(work / "device.cpp", args.keep / "device.cpp")
            (args.keep / "device.ir").write_text(ir, encoding="utf-8")
        ptx = translate(ir, kernels, args.arch, not args.no_ptx_opt, args.specialize_zero).encode("ascii")
        translated = perf_counter()
        if args.keep:
            (args.keep / "device.ptx").write_bytes(ptx)
        result = ptx
        if not args.ptx:
            (work / "device.ptx").write_bytes(ptx)
            cmd = [executable(args.ptxas), f"-arch={args.arch}", "device.ptx", "-o", "device.cubin"]
            # ptxas records options in .note.nv.tkinfo. Keep assembly independent of log verbosity.
            proc = subprocess.run([*cmd, "-v"], cwd=work, capture_output=True, text=True)
            diagnostic = proc.stdout + proc.stderr
            if args.verbose or proc.returncode or "warning" in diagnostic.lower():
                print(diagnostic, end="", file=sys.stderr)
            proc.check_returncode()
            result = (work / "device.cubin").read_bytes()
            if not result.startswith(b"\x7fELF"):
                raise ValueError("ptxas produced an invalid CUDA image")
        assembled = perf_counter()
        publish(args.output, result)
    if args.verbose:
        print("entries", ", ".join(k.name for k in kernels), file=sys.stderr)
        print(f"frontend {front-start:.4f}s, PTX {translated-front:.4f}s, "
              f"assembly {assembled-translated:.4f}s", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ftlc-cuda", description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-arch", "--arch", choices=ARCHITECTURES, default="sm_89")
    parser.add_argument("-O3", action="store_true", help="FTLC optimization level (default and only level)")
    parser.add_argument("--ptx", action="store_true", help="emit PTX without invoking ptxas")
    parser.add_argument("--no-ptx-opt", action="store_true", help="skip backend peephole optimizations")
    parser.add_argument("--specialize-zero", action="append", default=[], metavar="ENTRY.ARG",
                        help="guard a zero integer or null pointer fast path, repeatable")
    parser.add_argument("--keep", type=Path, metavar="NEW_DIR", help="save adapted source, IR and PTX")
    parser.add_argument("--ftlc", default=os.environ.get("FTLC", "ftlc"))
    parser.add_argument("--ptxas", default=os.environ.get("PTXAS", "ptxas"))
    parser.add_argument("-v", "--verbose", action="store_true")
    try:
        compile_file(parser.parse_args(argv))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ftlc-cuda: {exc}", file=sys.stderr)
        return 1
    return 0
