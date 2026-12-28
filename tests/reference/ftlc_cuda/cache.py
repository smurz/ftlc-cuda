"""Content-addressed intermediates in a private, caller-owned build directory."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

from .cli import publish


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


@lru_cache(maxsize=1)
def assembler_id(path, stat):
    # Avoid hashing a large binary once per job in a worker or batch build.
    return digest(path.read_bytes())


class Cache:
    def __init__(self, root, verbose):
        self.root = root
        self.verbose = verbose
        sources = {p.name: digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")}
        self.backend = digest(encode([sys.version, sources]))

    def fetch(self, stage, inputs, compile_stage):
        """Store bytes and diagnostics together. Torn or stale entries are misses."""
        key = digest(encode([stage, inputs]))
        path = self.root / stage / key
        try:
            checksum, payload = path.read_bytes().split(b"\n", 1)
            if checksum == digest(key.encode() + payload).encode():
                metadata, data = payload.split(b"\n", 1)
                info = json.loads(metadata)
                if data and isinstance(info, dict):
                    if self.verbose:
                        print("cache hit", stage, file=sys.stderr)
                    return data, info
        except (FileNotFoundError, ValueError):
            pass
        if self.verbose:
            print("cache miss", stage, file=sys.stderr)
        data, info = compile_stage()
        if not data:
            raise ValueError(f"empty {stage} cache input")
        payload = encode(info) + b"\n" + data
        path.parent.mkdir(parents=True, exist_ok=True)
        publish(path, digest(key.encode() + payload).encode() + b"\n" + payload)
        return data, info

    def ir(self, source, identity, compile_stage):
        return self.fetch("ir", [identity, digest(source.encode())], compile_stage)[0].decode()

    def ptx(self, source, ir, args, guards, compile_stage):
        inputs = [self.backend, digest(source.encode()), digest(ir.encode()), args.arch,
                  args.no_ptx_opt, guards, args.unroll, args.cooperative, args.fuse, args.tuning]
        return self.fetch("ptx", inputs, compile_stage)

    def cubin(self, assembler, arch, ptx, compile_stage):
        stat = assembler.stat()
        version = assembler_id(assembler, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        return self.fetch("cubin", [version, arch, "-v", digest(ptx)], compile_stage)
