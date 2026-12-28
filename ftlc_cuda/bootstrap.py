"""Overlap independent Python imports and staging of the pinned tool."""
import os
import sys
from threading import Thread

NONCE_BYTES = 16  # Make independent staging directories unique across processes.
COPY_SIZE = 8 << 20  # Bound each sendfile call and handle short transfers.


def stage(source, target):
    """Overlap hashing the first pages of the private image with copying the rest."""
    if sys.platform == "linux":
        try:
            with open(source, "rb") as src, open(target, "w+b") as dst:
                return copy_and_hash(src.fileno(), dst.fileno())
        except OSError:
            # Discard any partial sendfile output and verify the replacement in full.
            pass
    import shutil
    from hashlib import sha256

    shutil.copyfile(source, target)
    with open(target, "rb") as stream:
        return sha256(stream.read()).hexdigest()


def copy_and_hash(src, dst):
    split = os.sendfile(dst, src, None, COPY_SIZE)
    if not split:
        return None
    errors = []

    def finish():
        try:
            while os.sendfile(dst, src, None, COPY_SIZE):
                pass
        except Exception as error:
            errors.append(error)

    writer = Thread(target=finish)
    writer.start()
    try:
        import mmap
        from hashlib import sha256

        with mmap.mmap(dst, split, access=mmap.ACCESS_READ) as head:
            digest = sha256(head)
    finally:
        writer.join()
    if errors:
        raise errors[0]
    with mmap.mmap(dst, 0, access=mmap.ACCESS_READ) as data:
        with memoryview(data)[split:] as tail:
            digest.update(tail)
    return digest.hexdigest()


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
