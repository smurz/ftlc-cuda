"""Isolated multi-launch comparisons. These cases carry no weight in the single-kernel score."""

PIPELINES = {
    "mix_relu": ("mix", "relu"),
    "mix_loss": ("mix", "relu", "squared_error"),
    "bounded_loss": ("mix", "clamp_unit", "relu", "squared_error"),
}
REDUCTIONS = {
    "partial_activation": ("mix", "relu", "partial_sums"),
    "partial_loss": ("mix", "relu", "squared_error", "partial_sums"),
}
INDEXED = {
    "indexed_loss": ("gather", "mix", "relu", "squared_error", "partial_sums"),
    "permuted_loss": ("gather", "mix", "clamp_unit", "relu", "squared_error", "scatter"),
}
NORMALIZED = {
    "indexed_softmax": ("gather", "mix", "clamp_unit", "relu", "softmax"),
}
SUITES = {"normalized": NORMALIZED, "fusion": PIPELINES, "map-reduce": REDUCTIONS, "indexed": INDEXED}
CHAINS = {name: stages for suite in SUITES.values() for name, stages in suite.items()}
PARTIAL = {name for name, stages in CHAINS.items() if stages[-1] == "partial_sums"}
ARMS = ("stock", "ftlc", "manual", "fused")
CYCLE = 2 * len(ARMS)  # Every cyclic shift and its reverse.
