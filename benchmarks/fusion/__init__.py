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
SUITES = {"fusion": PIPELINES, "map-reduce": REDUCTIONS}
ARMS = ("stock", "ftlc", "manual", "fused")
CYCLE = 2 * len(ARMS)  # Every cyclic shift and its reverse.
