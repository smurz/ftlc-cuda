"""End-to-end CPU checks of the added ABI and register forwarding."""

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import tempfile
import unittest

from ftlc_cuda.backend import translate
from ftlc_cuda.cli import frontend, main
from ftlc_cuda.source import parse
from .ptx_model import launch

SOURCE = Path(__file__).resolve().parents[1] / "examples" / "elementwise.cu"
REQUEST = "bounded_loss=mix,clamp_unit,relu,squared_error"


@unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
class Fusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernels = parse(SOURCE.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            cls.ir = frontend(cls.kernels, os.environ["FTLC"], Path(tmp))

    def test_partial_grid_and_abi(self):
        original = translate(self.ir, self.kernels, "sm_89")
        ptx = translate(self.ir, self.kernels, "sm_89", fusions=[REQUEST, "twice=relu,relu"])
        self.assertTrue(ptx.startswith(original))
        fused = ptx.split(".entry bounded_loss(")[1].split("}")[0]
        self.assertEqual(fused.count("st.global."), 1)
        self.assertEqual(fused.count("ld.global."), 3)
        self.assertEqual(fused.count(".param ."), 6)
        for n, blocks in ((0, 1), (1, 1), (31, 1), (32, 1), (33, 1), (33, 2), (65, 3)):
            with self.subTest(n=n, blocks=blocks):
                x = [float(i % 11 - 5) for i in range(n)]
                y = [float(i % 7 - 3) for i in range(n)]
                t = [float(i % 5) for i in range(n)]
                blank = [-99.0] * n
                result = blank.copy()
                launch(ptx, "bounded_loss", [x, y, 0.25, t, result, n], (blocks, 1), (32, 1))
                expected = [(max(0, min(1, a / 4 + 0.75 * b)) - c)**2 for a, b, c in zip(x, y, t)]
                expected[blocks*32:] = blank[blocks*32:]
                self.assertEqual(result, expected)
                launch(ptx, "twice", [x, result, n], (blocks, 1), (32, 1))
                self.assertEqual(result, [max(0, a) for a in x[:blocks*32]] + blank[blocks*32:])

    def test_cache_policy_only_on_selected_maps(self):
        for arch, cooperative, expected in (("sm_89", True, 1), ("sm_86", True, 0), ("sm_89", False, 0)):
            ptx = translate(self.ir, self.kernels, arch, cooperative=cooperative, fusions=[REQUEST])
            self.assertTrue(ptx.startswith(translate(self.ir, self.kernels, arch, cooperative=cooperative)))
            added = ptx.split(".entry bounded_loss(")[1]
            self.assertEqual(added.count("ld.global.L2::cache_hint"), expected)
            self.assertEqual(added.count("st.global."), 1)

    def test_named_stages_and_reordered_inputs(self):
        # An output in the middle of the ABI and two uses of one input.
        source = """
            __global__ void shift(float offset, float *out, const float *x, unsigned size) {
                const unsigned k = threadIdx.x + blockDim.x * blockIdx.x;
                if (k < size) out[k] = x[k] + offset;
            }
            __global__ void scaled_square(const float *z, float scale, float *out, unsigned length) {
                const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
                if (k >= length) return;
                out[k] = scale * z[k] * z[k];
            }
        """
        kernels = parse(source)
        with tempfile.TemporaryDirectory() as tmp:
            ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
        ptx = translate(ir, kernels, "sm_89", fusions=["energy=shift,scaled_square"])
        fused = ptx.split(".entry energy(")[1]
        self.assertEqual(fused.count("ld.global."), 1)
        x = [-2.0, 0.5, 4.0]
        dest = [None] * len(x)
        launch(ptx, "energy", [0.5, x, 2.0, dest, len(x)], (1, 1), (32, 1))
        self.assertEqual(dest, [2 * (v + 0.5)**2 for v in x])

    def test_partial_sums(self):
        source = SOURCE.read_text() + "\n" + SOURCE.with_name("grid_stride.cu").read_text()
        request = "partial_loss=mix,relu,squared_error,partial_sums"
        kernels = parse(source)
        with tempfile.TemporaryDirectory() as tmp:
            ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
        for cooperative in (False, True):
            ptx = translate(ir, kernels, "sm_89", cooperative=cooperative, fusions=[request])
            fused = ptx.split(".entry partial_loss(")[1].split("}")[0]
            self.assertEqual("ld.global.L2::cache_hint.f32" in fused, cooperative)
            self.assertEqual("mul.f32 " in fused, cooperative)
            threads = 32
            for n in (0, 1, 63, 64, 65, 377):
                with self.subTest(n=n, cooperative=cooperative):
                    x = [float(i % 9 - 5) for i in range(n)]
                    y = [float(i % 7 - 3) for i in range(n)]
                    target = [float(i % 5) for i in range(n)]
                    terms = [(max(0, a / 4 + b * 0.75) - c)**2 for a, b, c in zip(x, y, target)]
                    out = [None] * (2 * threads)
                    launch(ptx, "partial_loss", [x, y, 0.25, target, out, n], (2, 1), (threads, 1))
                    self.assertEqual(out, [sum(terms[i::len(out)]) for i in range(len(out))])
        with self.assertRaises(ValueError):
            translate(ir, kernels, "sm_89", fusions=["wrong=partial_sums,relu"])
        for old, new in (("i += stride", "i += 1"), ("output[first]", "output[0]"),
                         ("total += input[i]", "total += input[i] * input[i]")):
            with self.subTest(old=old), tempfile.TemporaryDirectory() as tmp:
                self.assertIn(old, source)
                kernels = parse(source.replace(old, new))
                ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
                with self.assertRaises(ValueError):
                    translate(ir, kernels, "sm_89", fusions=[request])

    def test_index_and_normalization_require_exact_layout(self):
        source = "\n".join(SOURCE.with_name(name + ".cu").read_text()
                           for name in ("elementwise", "indexed", "softmax"))

        def compile_chain(text, request, cooperative=True):
            kernels = parse(text)
            with tempfile.TemporaryDirectory() as tmp:
                ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
            return translate(ir, kernels, "sm_89", fusions=[request], cooperative=cooperative)

        chain = "result=gather,mix,relu,softmax"
        for cooperative in (False, True):
            body = compile_chain(source, chain, cooperative).split(".entry result(")[1]
            self.assertEqual("shfl.sync.bfly" in body, cooperative)
            self.assertIn("map_store:", body)
            self.assertEqual(body.split(")")[0].count(".param"), 7)
        for old, new, request in (("x[index[i]]", "x[index[i] + 1]", chain),
                                  ("out[index[i]]", "out[index[i] + 1]", "result=mix,scatter"),
                                  ("/ sum", "* sum", chain),
                                  ("x[start + i]", "x[i]", chain)):
            self.assertIn(old, source)
            with self.assertRaisesRegex(ValueError, "cannot fuse"):
                compile_chain(source.replace(old, new), request)
        for request in ("result=relu,gather", "result=scatter,mix", "result=mix,softmax,relu"):
            with self.assertRaisesRegex(ValueError, "cannot fuse"):
                compile_chain(source, request)

    def test_bad_requests(self):
        for bad in (["new=relu"], ["relu=relu,mix"], ["out=relu,missing"], [REQUEST, REQUEST],
                    ["0bad=mix,relu"], ["trial=mix,relu_backward"], ["out=relu,"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                translate(self.ir, self.kernels, "sm_89", fusions=bad)

    def test_access_and_guard_rejections(self):
        source = SOURCE.read_text().split('extern "C" __global__ void relu_backward')[0]
        for old, changed in (("x[i]", "x[i + 1]"), ("y[i]", "y[0]"), ("i < n", "i <= n"),
                             ("x[i]", "x[i] + y[i]"), ("unsigned n", "int n"),
                             ("threadIdx.x", "threadIdx.y"), ("y[i] =", "y[i] = y[i + 1] =")):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                self.assertIn(old, source)
                kernels = parse(source.replace(old, changed))
                ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
                with self.assertRaisesRegex(ValueError, "cannot fuse"):
                    translate(ir, kernels, "sm_89", fusions=["out=relu,relu"])

    def test_failures_preserve_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "previous"
            dest.write_bytes(b"sentinel")
            for options in (["--fuse", "bad=relu,typo"], ["--fuse", REQUEST, "--fallback-nvcc"],
                            ["--fuse", REQUEST, "--optimize-ptx"], ["--fuse", REQUEST, "--batch"]):
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(main([str(SOURCE), "--ptx", *options, "-o", str(dest)]), 1)
                self.assertEqual(dest.read_bytes(), b"sentinel")
