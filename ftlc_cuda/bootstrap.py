"""Overlap independent Python imports and staging of the pinned tool."""
import os
import sys
from threading import Thread

NONCE_BYTES = 16  # Make independent staging directories unique across processes.
COPY_SIZE = 8 << 20  # Bound each sendfile call and handle short transfers.


def copy_tool(source, target):
    # Start copying before importing hashing and CLI dependencies.
    if sys.platform == "linux":
        with open(source, "rb") as src, open(target, "wb") as dst:
            try:
                while os.sendfile(dst.fileno(), src.fileno(), None, COPY_SIZE):
                    pass
                return
            except OSError:
                # Filesystems without sendfile may have transferred a prefix.
                src.seek(0)
                dst.seek(0)
                dst.truncate()
                import shutil
                shutil.copyfileobj(src, dst, COPY_SIZE)
    else:
        import shutil
        shutil.copyfile(source, target)


def stage(source, target):
    copy_tool(source, target)
    from hashlib import sha256
    import mmap

    with open(target, "rb") as stream:
        if not os.fstat(stream.fileno()).st_size:
            return None
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return sha256(data).hexdigest()


class Staging(Thread):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.error = None
        self.temp = None

    def run(self):
        try:
            base = os.environ.get("TMPDIR") or "/tmp"
            path = os.path.abspath(os.path.join(base, "ftlc-stage-" + os.urandom(NONCE_BYTES).hex()))
            try:
                os.mkdir(path, 0o700)
            except OSError:
                import tempfile
                path = tempfile.mkdtemp(prefix="ftlc-stage-")
            self.temp = path
            self.path = os.path.join(path, "ftlc")
            self.digest = stage(self.source, self.path)
        except Exception as exc:
            self.error = exc


def main():
    # The command parser remains authoritative, including explicit tool overrides.
    path = os.environ.get("FTLC")
    if sys.platform != "linux" or not path or not os.path.isfile(path) or any(
            arg in ("-h", "--help", "--optimize-ptx") or arg.startswith("--ftlc") for arg in sys.argv[1:]):
        from . import cli
        return cli.main()

    copy = Staging(path)
    copy.start()
    try:
        from . import cli
        return cli.main(prepared=copy)
    finally:
        copy.join()
        if copy.temp:
            try:
                os.unlink(copy.path)
            except FileNotFoundError:
                pass
            os.rmdir(copy.temp)
