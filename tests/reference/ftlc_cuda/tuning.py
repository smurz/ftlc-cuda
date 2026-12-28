"""Architecture-bound overrides for recognized schedules. Profiles contain data only."""

import json

# Powers of two divide a full warp. The two softmax loops also divide 48 and 64.
# The remaining caps bound live operands and the register footprint of each tile.
OPTIONS = {
    "sparse_dot": {"group": (8, 16, 32), "depth": (4, 6, 8, 10)},
    "normalize_exp": {"group": (4, 8, 16)},
    "matvec": {"fragments": (2, 3, 4), "unroll": (8, 16, 32)},
    "matmul": {"depth": (4, 8, 16), "unroll": (8, 16, 32)},
    "strided_sum": {"depth": (8, 16, 32)},
}


def validate(profile, arch):
    if (not isinstance(profile, dict) or set(profile) != {"arch", "schedules"}
            or profile["arch"] != arch or not isinstance(profile["schedules"], dict)):
        raise ValueError("invalid tuning profile or architecture mismatch")
    for rule, settings in profile["schedules"].items():
        if rule not in OPTIONS or not isinstance(settings, dict) or not settings:
            raise ValueError(f"invalid tuning rule {rule}")
        for option, value in settings.items():
            if type(value) is not int or value not in OPTIONS[rule].get(option, ()):
                raise ValueError(f"unsupported tuning option {rule}.{option}")
    return profile["schedules"]


def read_profile(path, arch):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate tuning key")
        return result

    return validate(json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique), arch)
