"""Closed CUDA loop idioms for optional cooperative scheduling.

Match the complete typed computation after builtin substitution. Local and
parameter names are bindings. Unknown effects, changed operators or extra
statements always keep the scalar lowering.
"""

import re

TOKENS = re.compile(r"[A-Za-z_]\w*|\d+\.\d+f?|\d+u?|\+\+|--|>>|<<|&&|\|\||\S")
INDEX = "const unsigned idx = ftlc_ctaid_x * ftlc_ntid_x + ftlc_tid_x;"
ROW = INDEX + "if (idx >= rows) return;"
MAXIMUM = """
    const unsigned start = idx * width;
    float high = input[start];
    for (unsigned k = 1; k < width; ++k) high = fmaxf(high, input[start + k]);
"""
PROBABILITY = "__expf(input[start + k] - high)"


def tokens(code):
    # Equivalent spellings of unsigned int and an unused post-increment.
    code = re.sub(r"\b(?:uint32_t|unsigned\s+int)\b", "unsigned", code)
    code = re.sub(r";\s*(\w+)\s*\+\+\s*\)", r"; ++\1)", code)
    for axis in "xyz":
        thread = f"ftlc_tid_{axis}"
        block = f"ftlc_ctaid_{axis}"
        size = f"ftlc_ntid_{axis}"
        code = re.sub(rf"\b{size}\s*\*\s*{block}\b", f"{block} * {size}", code)
        code = re.sub(rf"=\s*{thread}\s*\+\s*{block}\s*\*\s*{size}\s*;",
                      f"= {block} * {size} + {thread};", code)
    # Braces around one expression statement leave no additional local scope.
    code = re.sub(r"\{\s*([^{};]+;)\s*\}", r"\1", code)
    return tuple(t for t in TOKENS.findall(code) if t != "const")


class Pattern:
    def __init__(self, parameters, locals_, computation, shared=None):
        self.shared = shared
        self.parameters = parameters
        self.locals = set(locals_.split())
        self.body = tokens(computation)

    def bind(self, kernel):
        arrays = [p for p in kernel.inputs if p.shared_bytes]
        if kernel.preamble or len(arrays) != int(self.shared is not None):
            return
        if arrays and not arrays[0].declaration.startswith("volatile float *"):
            return
        params = {p.name: p for p in kernel.inputs if not p.builtin}
        if len(params) != len(self.parameters):
            return
        actual = tokens(kernel.body)
        if len(actual) != len(self.body):
            return
        bindings = {}
        for role, token in zip(self.body, actual):
            if role in self.parameters:
                if token not in params:
                    return
                declaration = params[token].declaration.removesuffix(token)
                spec = "".join(t for t in tokens(declaration) if t not in ("__restrict__", "__restrict"))
                if spec != self.parameters[role]:
                    return
            elif role == self.shared:
                if token != arrays[0].name:
                    return
            elif role in self.locals:
                if token in params or not token.isidentifier() or token.startswith("ftlc_"):
                    return
            elif role != token:
                return
            else:
                continue
            if bindings.setdefault(role, token) != token:
                return
        if len(set(bindings.values())) != len(bindings):
            return
        return {key: params[bindings[key]].symbol for key in self.parameters}


INCLUSIVE_SCAN = Pattern(
    dict(src="float*", dst="float*", count="unsigned"), "lane idx sum offset",
    """
    const unsigned lane = ftlc_tid_x;
    const unsigned idx = ftlc_ctaid_x * ftlc_ntid_x + lane;
    float sum = idx < count ? src[idx] : 0.0f;
    for (unsigned offset = 1; offset < ftlc_ntid_x; offset *= 2) {
        scratch[lane] = sum;
        ftlc_barrier(0);
        if (lane >= offset) sum += scratch[lane - offset];
        ftlc_barrier(0);
    }
    if (idx < count) dst[idx] = sum;
    """, shared="scratch")

HISTOGRAM = Pattern(
    dict(src="unsigned*", count="unsigned", bins="unsigned*", size="unsigned"), "idx",
    INDEX + "if (idx < count && src[idx] < size) atomicAdd(bins + src[idx], 1u);")

SPARSE_DOT = Pattern(
    dict(offsets="unsigned*", columns="unsigned*", weights="float*", vector="float*",
         dst="float*", rows="unsigned"), "idx end k sum",
    ROW + """
    const unsigned end = offsets[idx + 1];
    float sum = 0.0f;
    for (unsigned k = offsets[idx]; k < end; ++k)
        sum += weights[k] * vector[columns[k]];
    dst[idx] = sum;
    """)

NORMALIZE_EXP = Pattern(
    dict(input="float*", output="float*", rows="unsigned", width="unsigned"), "idx start high k sum",
    ROW + MAXIMUM + f"""
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) sum += {PROBABILITY};
    for (unsigned k = 0; k < width; ++k) output[start + k] = {PROBABILITY} / sum;
    """)

TRANSPOSE = Pattern(
    dict(src="float*", dst="float*", width="int", height="int"), "x y",
    """
    const int x = ftlc_ctaid_x * ftlc_ntid_x + ftlc_tid_x;
    const int y = ftlc_ctaid_y * ftlc_ntid_y + ftlc_tid_y;
    if (x < width && y < height) dst[x * height + y] = src[y * width + x];
    """)
