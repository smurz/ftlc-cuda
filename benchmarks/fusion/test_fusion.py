"""Check all pipeline slots and reject corrupted fusion evidence without a GPU."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from . import ARMS, CYCLE, PIPELINES, REDUCTIONS
    from .measure import fixture, geometry
    from .report import scores, validate
    from ..cases import SIZES
    from ..run import DEFAULT_BATCH, orders


@unittest.skipIf(np is None, "requires numpy")
class FusionHarness(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
    def test_stage_arguments_and_intermediates(self):
        from ftlc_cuda.backend import translate
        from ftlc_cuda.cli import frontend
        from ftlc_cuda.source import parse
        from tests.ptx_model import launch

        source = Path(__file__).resolve().parents[2] / "examples" / "elementwise.cu"
        kernels = parse(source.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
        requests = [k + "=" + ",".join(stages) for k, stages in PIPELINES.items()]
        ptx = translate(ir, kernels, "sm_89", cooperative=True, fusions=requests)
        for name in PIPELINES:
            case, scratch, plans = fixture("edge", 0, name)
            for arm in ("ftlc", "fused"):
                values = [a.tolist() if isinstance(a, np.ndarray) else a for a in case.args]
                for kernel, slots in plans[arm]:
                    launch(ptx, kernel, [values[i] for i in slots], case.grid[:2], case.block[:2])
                self.assertEqual(values[case.out], case.expected.tolist())
                for i, expected in scratch.items():
                    reference = expected if arm == "ftlc" else case.args[i]
                    self.assertEqual(values[i], reference.tolist())

    @unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
    def test_partial_reduction_launches(self):
        from ftlc_cuda.backend import translate
        from ftlc_cuda.cli import frontend
        from ftlc_cuda.source import parse
        from tests.ptx_model import launch
        from .build import sources

        kernels = parse(sources("map-reduce")["ftlc"].decode())
        with tempfile.TemporaryDirectory() as tmp:
            ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
        requests = [key + "=" + ",".join(stages) for key, stages in REDUCTIONS.items()]
        ptx = translate(ir, kernels, "sm_89", fusions=requests)
        # Force multiple grid-stride iterations on the small CPU interpreter fixture.
        with patch("benchmarks.fusion.measure.STRIDE_BLOCKS", 1):
            for name in REDUCTIONS:
                case, scratch, plans = fixture("edge", 0, name)
                for arm in ("ftlc", "fused"):
                    values = [a.tolist() if isinstance(a, np.ndarray) else a for a in case.args]
                    for kernel, slots in plans[arm]:
                        grid = geometry(case, kernel).grid
                        launch(ptx, kernel, [values[i] for i in slots], grid[:2], case.block[:2])
                    self.assertEqual(values[case.out], case.expected.tolist())
                    for i, expected in scratch.items():
                        reference = expected if arm == "ftlc" else case.args[i]
                        self.assertEqual(values[i], reference.tolist())

    def test_protocol_and_faults(self):
        config = dict(arch="sm_89")
        records = [dict(event="start", suite="fusion", arch=config["arch"], build=config, seed=0,
                        batch=DEFAULT_BATCH, pairs=CYCLE, check_only=False, time=1)]
        with patch.dict(SIZES, {"edge": 33}, clear=True):
            for name in PIPELINES:
                case, _, plans = fixture("edge", 0, name)
                key = "edge/" + name
                records.append(dict(event="case", key=key, grid=case.grid, block=case.block, plans=plans))
                records.extend(dict(event="checked", arm=arm) for arm in ARMS)
                for i, order in enumerate(orders(ARMS, CYCLE)):
                    times = dict(stock=4, ftlc=3, manual=2, fused=1)
                    records.append(dict(event="pair", index=i, order=order, us=times))
                records.append(dict(event="verified", key=key))
            records.append(dict(event="complete", time=2, count=len(PIPELINES)))
            rows = json.loads(json.dumps(records))
            _, results = validate(rows, config)
            self.assertAlmostEqual(scores(results)[0], 4)
            for broken in (rows[:-1], rows + [{"event": "FAIL"}], rows[1:]):
                with self.assertRaises(ValueError):
                    validate(broken, config)
            for change in (dict(order=list(ARMS)), dict(us={}), dict(us=dict.fromkeys(ARMS, 0))):
                altered = deepcopy(rows)
                altered[-3].update(change)
                with self.assertRaises(ValueError):
                    validate(altered, config)
            altered = deepcopy(rows)
            altered[1]["plans"]["fused"] = altered[1]["plans"]["ftlc"]
            with self.assertRaises(ValueError):
                validate(altered, config)
