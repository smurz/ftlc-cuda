"""Compile device-only CUDA source through FTLC text IR and optionally NVIDIA ptxas."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from . import ARCHITECTURES
from .bootstrap import stage
from .loops import UNROLL_WIDTHS
from .source import adapt, parse

# The text IR is tied to this Linux x86-64 release, including its spelling of memory operations.
FTLC_SHA256 = "35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c"


def executable(name):
    path = shutil.which(name)
    if not path:
        raise ValueError(f"cannot find executable {name}")
    return Path(path).resolve()


def verified_compiler(ftlc, work, prepared=None):
    # Validate the exact bytes we execute. A copied compiler also works with read-only WSL mounts.
    if prepared is not None and prepared.source == ftlc:
        prepared.join()
        if prepared.error:
            raise prepared.error
        compiler = Path(prepared.path)
        digest = prepared.digest
    else:
        compiler = work / "ftlc"
        path = Path(ftlc)
        digest = stage(path if path.is_file() else executable(ftlc), compiler)
    if digest != FTLC_SHA256:
        raise ValueError("expected the FTLC 0.4.26 Linux x64 release")
    compiler.chmod(0o500)
    return compiler


def frontend(kernels, ftlc, work):
    return emit_ir(kernels, verified_compiler(ftlc, work), work)


def emit_ir(kernels, compiler, work):
    (work / "device.cpp").write_text(adapt(kernels), encoding="utf-8")
    return run_frontend(compiler, work)


def run_frontend(compiler, work):
    command = [compiler, "--emit-ir", "-O3", "-std=c++20", "device.cpp"]
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, text=True) as proc:
        # Initialize lowering while the frontend parses the first translation unit.
        from . import backend
        ir, _ = proc.communicate()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command, output=ir)
        return ir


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


def assemble(args, work, ptx):
    assembler = executable(args.ptxas)

    def produce():
        (work / "device.ptx").write_bytes(ptx)
        # ptxas records options in .note.nv.tkinfo. Keep assembly independent of verbosity.
        cmd = [assembler, f"-arch={args.arch}", "device.ptx", "-o", "device.cubin", "-v"]
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
        diagnostic = proc.stdout + proc.stderr
        if proc.returncode:
            print(diagnostic, end="", file=sys.stderr)
            proc.check_returncode()
        result = (work / "device.cubin").read_bytes()
        if not result.startswith(b"\x7fELF"):
            raise ValueError("ptxas produced an invalid CUDA image")
        return result, {"diagnostic": diagnostic}

    result, info = args.cache.cubin(assembler, args.arch, ptx, produce) if args.cache else produce()
    diagnostic = info["diagnostic"]
    if args.verbose or "warning" in diagnostic.lower():
        print(diagnostic, end="", file=sys.stderr)
    return result


def lower(args, kernels, source, ir):
    from .specialize import discover
    guards = discover(kernels) if args.auto_specialize else args.specialize_zero
    if args.verbose and guards:
        print("guarded parameters", ", ".join(guards), file=sys.stderr)

    def produce():
        from .backend import translate
        schedules = {}
        ptx = translate(ir, kernels, args.arch, not args.no_ptx_opt, guards,
                        args.unroll, args.cooperative, schedules, args.fuse, args.tuning)
        return ptx.encode("ascii"), schedules

    ptx, schedules = args.cache.ptx(source, ir, args, guards, produce) if args.cache else produce()
    if args.cooperative and args.verbose:
        print("cooperative entries", len(schedules), file=sys.stderr)
        for name, rule in schedules.items():
            print("cooperative schedule", name, "->", rule, file=sys.stderr)
    return ptx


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
            from .nvptx import guarded_ptx
            front = perf_counter()
            names = "PTX input"
            ptx = guarded_ptx(source, args.arch, args.specialize_zero).encode("ascii")
        else:
            try:
                kernels = parse(source)
            except ValueError as exc:
                return fallback(args, work, exc)
            names = ", ".join([*(k.name for k in kernels), *(s.partition("=")[0] for s in args.fuse)])
            if compiler is None:
                compiler = verified_compiler(args.ftlc, work, args.prepared)
            if args.cache:
                adapted = adapt(kernels)
                (work / "device.cpp").write_text(adapted, encoding="utf-8")
                ir = args.cache.ir(adapted, FTLC_SHA256, lambda: (run_frontend(compiler, work).encode(), {}))
            else:
                ir = emit_ir(kernels, compiler, work)
            front = perf_counter()
            if args.keep:
                shutil.copyfile(work / "device.cpp", args.keep / "device.cpp")
                (args.keep / "device.ir").write_text(ir, encoding="utf-8")
            try:
                ptx = lower(args, kernels, source, ir)
            except ValueError as exc:
                return fallback(args, work, exc)
        translated = perf_counter()
        if args.keep:
            (args.keep / "device.ptx").write_bytes(ptx)
        result = ptx if args.ptx else assemble(args, work, ptx)
        assembled = perf_counter()
        publish(args.output, result)
    if args.verbose:
        print("entries", names, file=sys.stderr)
        print(f"frontend {front-start:.4f}s, PTX {translated-front:.4f}s, "
              f"assembly {assembled-translated:.4f}s", file=sys.stderr)


def estimate_cost(source):
    # Start loop-heavy multi-entry modules early to avoid a lone assembler at the end.
    try:
        text = source.read_bytes()
    except OSError:
        # Leave input diagnostics to the compiler, even if the scheduler cannot inspect a file.
        return (0, 0, 0)
    loops = text.count(b"for") + text.count(b"while")
    return (loops * text.count(b"__global__"), loops, len(text))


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
        compiler = verified_compiler(args.ftlc, Path(temp), args.prepared)

        def compile_one(source, name):
            if args.verbose:
                print("compiling", source, file=sys.stderr)
            opts = argparse.Namespace(**vars(args))
            opts.source, opts.output = source, result / name
            try:
                compile_file(opts, compiler)
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                raise ValueError(f"{source}: {exc}") from exc

        if args.jobs == 1:
            for source, name in zip(args.sources, outputs, strict=True):
                compile_one(source, name)
        else:
            from concurrent.futures import ThreadPoolExecutor

            # Wait for running tools before removing the verified copy or staging area.
            pending = sorted(zip(args.sources, outputs, strict=True),
                             key=lambda pair: estimate_cost(pair[0]), reverse=True)
            pool = ThreadPoolExecutor(max_workers=min(args.jobs, len(outputs)))
            try:
                for _ in pool.map(compile_one, *zip(*pending)):
                    pass
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        if os.path.lexists(args.output):
            raise ValueError("batch output directory already exists")
        result.rename(args.output)


def compile_stream(args):
    """Process one JSON request at a time in a caller-owned build process."""
    import json

    if args.sources or args.output or args.batch or args.keep or args.optimize_ptx:
        raise ValueError("--worker reads CUDA input and output paths from stdin")
    failed = False
    with tempfile.TemporaryDirectory() as temp:
        compiler = verified_compiler(args.ftlc, Path(temp), args.prepared)
        for line in sys.stdin:
            try:
                pair = json.loads(line)
                if not (isinstance(pair, list) and len(pair) == 2
                        and all(isinstance(path, str) and path for path in pair)):
                    raise ValueError("expected [source, output] paths")
                args.source, args.output = map(Path, pair)
                compile_file(args, compiler)
                reply = {"ok": True}
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                reply = {"ok": False, "error": str(exc)}
                failed = True
            print(json.dumps(reply), flush=True)
    return int(failed)


def main(argv=None, prepared=None):
    parser = argparse.ArgumentParser(prog="ftlc-cuda", description=__doc__)
    parser.add_argument("sources", type=Path, nargs="*", metavar="source")
    parser.add_argument("--cache-dir", type=Path, help="reuse IR, PTX and CUBINs in a trusted private directory")
    parser.add_argument("--tuning-profile", type=Path, metavar="JSON", help="schedule settings from benchmarks.tune")
    parser.add_argument("--worker", action="store_true", help="accept one JSON path pair per line on stdin")
    parser.add_argument("--batch", action="store_true", help="compile sources into a new output directory")
    parser.add_argument("-j", "--jobs", type=int, help="maximum simultaneous batch compilations (default 1)")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("-arch", "--arch", choices=ARCHITECTURES, default="sm_89")
    parser.add_argument("-O3", action="store_true", help="FTLC optimization level (default and only level)")
    parser.add_argument("--ptx", action="store_true", help="emit PTX without invoking ptxas")
    parser.add_argument("--unroll", type=int, choices=UNROLL_WIDTHS,
                        help="override automatic counted-loop width (1 disables)")
    parser.add_argument("--fuse", action="append", default=[], metavar="NAME=FIRST,SECOND,...",
                        help="add a fused FP32 map with register forwarding, repeatable")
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
        args.prepared = prepared
        args.cache = None
        if args.cache_dir:
            from .cache import Cache
            if args.fallback_nvcc or args.optimize_ptx:
                raise ValueError("--cache-dir requires CUDA input without NVCC fallback")
            args.cache = Cache(args.cache_dir, args.verbose)
        args.tuning = None
        if args.tuning_profile:
            from .tuning import read_profile
            if not args.cooperative or args.no_ptx_opt or args.optimize_ptx or args.fallback_nvcc:
                raise ValueError("--tuning-profile requires cooperative CUDA without NVCC fallback")
            args.tuning = read_profile(args.tuning_profile, args.arch)
        if args.jobs is not None and (not args.batch or args.jobs < 1):
            raise ValueError("--jobs requires --batch and a positive integer")
        if args.jobs is None:
            args.jobs = 1
        if args.fuse and (args.optimize_ptx or args.fallback_nvcc or args.auto_specialize
                          or args.specialize_zero or args.batch):
            raise ValueError("--fuse requires single-source CUDA without guards or NVCC fallback")
        if args.worker:
            return compile_stream(args)
        if not args.sources or not args.output:
            raise ValueError("expected CUDA input and an output path")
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
