"""Fuse a typed map prefix into the loads of stable row softmax."""

import math

from .cooperative import version
from .intrinsics import f32
from .ir import Instruction, KernelBody
from .patterns import NORMALIZE_EXP
from .warp import normalize_exp


class NormalizedBody(KernelBody):
    def __init__(self, pipeline, result):
        # Only the maps' external arguments survive. The row loop supplies their index.
        self.params = [i for i in pipeline.head if i.op == "Arg"
                       and not pipeline.inputs[int(i.args[0][1:])].builtin]
        self.terminal = {}
        for key in ("output", "rows", "width"):
            pipeline.argument(NORMALIZE_EXP.parameters[key], key)
            self.terminal[key] = pipeline.inputs[-1].symbol
        block = [*pipeline.head, *pipeline.active, Instruction("", "", "Ret", ())]
        super().__init__({"b0": block}, tuple(pipeline.inputs))
        self.map_code = [line for inst in pipeline.active for line in self.emit("b0", inst)]
        self.index = self.value(pipeline.index, "i32")
        self.result = self.value(result, "f32")

    def evaluate(self, index, dst, predicate=""):
        # Predicate the entire prefix, including every indirect memory access.
        yield f"{predicate}mov.u32 {self.index}, {index};"
        for inst in self.map_code:
            yield predicate + inst
        yield f"{predicate}mov.f32 {dst}, {self.result};"

    def lower(self, cooperative, tuning):
        params = [line for inst in self.params for line in self.emit("b0", inst)]
        settings = (tuning or {}).get("normalize_exp", {})

        def scheduled():
            if cooperative:
                yield from normalize_exp(mapper=self.evaluate, **settings)
            else:
                yield "bra.uni ftlc_scalar;"

        return params + version(NORMALIZE_EXP, self.terminal, scheduled, list(self.scalar()))

    def scalar(self):
        # Partial warps and wide rows keep the original three traversals.
        yield "mov.u32 %u_tid, %tid.x;"
        yield "mov.u32 %u_cta, %ctaid.x;"
        yield "mov.u32 %u_size, %ntid.x;"
        yield "mad.lo.u32 %u_row, %u_cta, %u_size, %u_tid;"
        yield "setp.ge.u32 %p_exit, %u_row, %u_rows;"
        yield "@%p_exit ret;"
        yield "setp.eq.u32 %p_exit, %u_width, 0;"
        yield "@%p_exit ret;"
        yield "mul.lo.u32 %u_start, %u_row, %u_width;"
        yield "mov.f32 %f_high, 0fFF800000;"
        yield "mov.f32 %f_total, 0f00000000;"
        for stage in ("maximum", "total", "store"):
            yield "mov.u32 %u_col, 0;"
            yield f"map_{stage}:"
            yield "add.u32 %u_index, %u_start, %u_col;"
            yield from self.evaluate("%u_index", "%f_item")
            if stage == "maximum":
                yield "max.f32 %f_high, %f_high, %f_item;"
            else:
                yield "sub.rn.f32 %f_diff, %f_item, %f_high;"
                yield f"mul.rn.f32 %f_log, %f_diff, {f32(math.log2(math.e))};"
                yield "ex2.approx.ftz.f32 %f_term, %f_log;"
                if stage == "total":
                    yield "add.rn.f32 %f_total, %f_total, %f_term;"
                else:
                    yield "div.rn.f32 %f_prob, %f_term, %f_total;"
                    yield "mad.wide.u32 %a_dest, %u_index, 4, %a_output;"
                    yield "st.global.f32 [%a_dest], %f_prob;"
            yield "add.u32 %u_col, %u_col, 1;"
            yield "setp.lt.u32 %p_more, %u_col, %u_width;"
            yield f"@%p_more bra map_{stage};"
        yield "ret;"
