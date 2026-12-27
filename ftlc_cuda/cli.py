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
from .loops import DEFAULT_UNROLL, UNROLL_WIDTHS
from .nvptx import guarded_ptx
from .source import adapt, parse
from .specialize import discover

# The text IR is tied to this Linux x86-64 release, including its spelling of memory operations.
FTLC_SHA256 = "35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c"


def executable(name):
    path = shutil.which(name)
    if not path:
        raise ValueError(f"cannot find executable {name}")
    return Path(path).resolve()


def verified_compiler(ftlc, work):
    # Validate the exact bytes we execute. A copied compiler also works with read-only WSL mounts.
    compiler = work / "ftlc"
    path = Path(ftlc)
    shutil.copyfile(path if path.is_file() else executable(ftlc), compiler)
    if sha256(compiler.read_bytes()).hexdigest() != FTLC_SHA256:
        raise ValueError("expected the FTLC 0.4.26 Linux x64 release")
    compiler.chmod(0o500)
    return compiler


def frontend(kernels, ftlc, work):
    return emit_ir(kernels, verified_compiler(ftlc, work), work)


def emit_ir(kernels, compiler, work):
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


def fallback(args, work, reason):
    if not args.fallback_nvcc or args.specialize_zero or args.auto_specialize or args.optimize_ptx:
        raise reason
    print(f"ftlc-cuda: falling back to NVCC ({reason})", file=sys.stderr)
    path = work / ("fallback.ptx" if args.ptx else "fallback.cubin")
    cmd = [executable(args.nvcc), "-std=c++20", "-O3", "--ptx" if args.ptx else "--cubin",
           f"-arch={args.arch}", str(args.source.resolve()), "-o", str(path)]
    subprocess.run(cmd, check=True)
    data = path.read_bytes()
    if not data or (not args.ptx and not data.startswith(b"\x7fELF")):
        raise ValueError("invalid NVCC output")
    publish(args.output, data)


def compile_file(args, compiler=None):
    if args.source.resolve() == args.output.resolve():
        raise ValueError("output would overwrite the source")
    if args.cooperative and (args.no_ptx_opt or args.optimize_ptx):
        raise ValueError("cooperative scheduling requires CUDA source and PTX optimization")
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    source = args.source.read_text(encoding="utf-8-sig")
    if args.auto_specialize and (args.specialize_zero or args.optimize_ptx):
        raise ValueError("automatic guards require CUDA input and no explicit guards")
    with tempfile.TemporaryDirectory(prefix="ftlc-cuda-") as temp:
        work = Path(temp)
        if args.optimize_ptx:
            front = perf_counter()
            names = "PTX input"
            ptx = guarded_ptx(source, args.arch, args.specialize_zero).encode("ascii")
        else:
            try:
                kernels = parse(source)
            except ValueError as exc:
                return fallback(args, work, exc)
            names = ", ".join(k.name for k in kernels)
            ir = emit_ir(kernels, compiler or verified_compiler(args.ftlc, work), work)
            front = perf_counter()
            if args.keep:
                shutil.copyfile(work / "device.cpp", args.keep / "device.cpp")
                (args.keep / "device.ir").write_text(ir, encoding="utf-8")
            guards = discover(kernels) if args.auto_specialize else args.specialize_zero
            if args.verbose and guards:
                print("guarded parameters", ", ".join(guards), file=sys.stderr)
            try:
                schedules = {}
                ptx = translate(ir, kernels, args.arch, not args.no_ptx_opt, guards,
                                args.unroll, args.cooperative, schedules).encode("ascii")
                if args.cooperative and args.verbose:
                    print("cooperative entries", len(schedules), file=sys.stderr)
                    for name, rule in schedules.items():
                        print("cooperative schedule", name, "->", rule, file=sys.stderr)
            except ValueError as exc:
                return fallback(args, work, exc)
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
        print("entries", names, file=sys.stderr)
        print(f"frontend {front-start:.4f}s, PTX {translated-front:.4f}s, "
              f"assembly {assembled-translated:.4f}s", file=sys.stderr)


def compile_batch(args):
    """Use a private verified compiler copy for this invocation only."""
    if args.optimize_ptx or args.keep or args.specialize_zero:
        raise ValueError("batch mode requires CUDA input without --keep or explicit guards")
    suffix = ".ptx" if args.ptx else ".cubin"
    outputs = [src.stem + suffix for src in args.sources]
    if len(set(outputs)) != len(outputs):
        raise ValueError("duplicate output name in batch")
    if os.path.lexists(args.output):
        raise ValueError("batch output directory must be new")
    # Stage the whole batch. A failed input must leave no partial output.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage, tempfile.TemporaryDirectory() as temp:
        result = Path(stage) / "outputs"
        result.mkdir()
        compiler = verified_compiler(args.ftlc, Path(temp))
        for source, name in zip(args.sources, outputs, strict=True):
            if args.verbose:
                print("compiling", source, file=sys.stderr)
            opts = argparse.Namespace(**vars(args))
            opts.source, opts.output = source, result / name
            try:
                compile_file(opts, compiler)
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{source}: {exc}") from exc
        if os.path.lexists(args.output):
            raise ValueError("batch output directory already exists")
        result.rename(args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ftlc-cuda", description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", metavar="source")
    parser.add_argument("--batch", action="store_true", help="compile sources into a new output directory")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-arch", "--arch", choices=ARCHITECTURES, default="sm_89")
    parser.add_argument("-O3", action="store_true", help="FTLC optimization level (default and only level)")
    parser.add_argument("--ptx", action="store_true", help="emit PTX without invoking ptxas")
    parser.add_argument("--unroll", type=int, choices=UNROLL_WIDTHS, default=DEFAULT_UNROLL,
                        help="maximum width for simple read-only counted loops (1 disables)")
    parser.add_argument("--cooperative", action="store_true",
                        help="allow independent output scheduling, privatized atomics and FP reassociation")
    parser.add_argument("--no-ptx-opt", action="store_true", help="skip backend peephole optimizations")
    parser.add_argument("--specialize-zero", action="append", default=[], metavar="ENTRY.ARG",
                        help="guard a zero integer or null pointer fast path, repeatable")
    parser.add_argument("--auto-specialize", action="store_true", help="guard simple if(arg) tests")
    parser.add_argument("--optimize-ptx", action="store_true", help="version flat NVCC PTX by ENTRY.index")
    parser.add_argument("--fallback-nvcc", action="store_true", help="try NVCC on unsupported CUDA syntax or IR")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--keep", type=Path, metavar="NEW_DIR", help="save adapted source, IR and PTX")
    parser.add_argument("--ftlc", default=os.environ.get("FTLC", "ftlc"))
    parser.add_argument("--ptxas", default=os.environ.get("PTXAS", "ptxas"))
    parser.add_argument("-v", "--verbose", action="store_true")
    try:
        args = parser.parse_intermixed_args(argv)
        if args.batch:
            compile_batch(args)
        elif len(args.sources) == 1:
            args.source = args.sources[0]
            compile_file(args)
        else:
            raise ValueError("use --batch for multiple sources")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ftlc-cuda: {exc}", file=sys.stderr)
        return 1
    return 0
