"""First-order transformer training budget in decimal units. No cloud calls."""

import argparse
import json
import math


def estimate(total_b, active_b, tokens_t, sustained_tflops, hourly, gpus, minimum_days=0):
    values = (total_b, active_b, tokens_t, sustained_tflops, hourly)
    if (
        not all(math.isfinite(v) and v > 0 for v in values)
        or active_b > total_b
        or type(gpus) is not int
        or gpus < 1
        or not math.isfinite(minimum_days)
        or minimum_days < 0
    ):
        raise ValueError("require positive finite inputs, integer GPU count and active <= total")
    work = 6 * (active_b * 1e9) * (tokens_t * 1e12)
    hours = work / (sustained_tflops * 1e12 * 3600)
    return dict(
        approx_flops=work,
        gpu_hours=hours,
        rental_usd=hours * hourly,
        billed_usd=max(hours, minimum_days * 24 * gpus) * hourly,
        days_at_sustained_rate=hours / (24 * gpus),
        bf16_weights_gb=2 * total_b,
        training_state_gb_at_16_bytes_per_parameter=16 * total_b,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        ("total-b", "total billions of parameters"),
        ("active-b", "mean active billions per token, including shared layers"),
        ("tokens-t", "trillions of training tokens"),
        ("sustained-tflops", "effective per-GPU throughput including communication and stalls"),
        ("hourly", "USD per GPU hour"),
    ):
        parser.add_argument("--" + name, type=float, required=True, help=help_text)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--minimum-days", type=float, default=0, help="Minimum cluster reservation")
    args = vars(parser.parse_args())
    print(json.dumps(dict(inputs=args, estimate=estimate(**args)), indent=2, allow_nan=False))
