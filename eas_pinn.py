"""
eas_pinn.py — Unified entry point for EAS SPS PINN Project (Bagian 1–4 + Bonus).

Usage:
  python eas_pinn.py --part 1
  python eas_pinn.py --part 2
  python eas_pinn.py --part 3
  python eas_pinn.py --part 4
  python eas_pinn.py --part bonus
  python eas_pinn.py --part all
"""

from __future__ import annotations

import argparse
import json

SEED = 2026


def part1() -> dict:
    from src.uci308_flow.part1_6_spectrum import run_part1_6
    from src.uci322_dynamic.part1_preprocess import run_part1_uci322

    res_322 = run_part1_uci322()
    res_308 = run_part1_6()
    return {"uci322": res_322, "uci308": res_308}


def part2() -> dict:
    from src.uci322_dynamic.part2_sysid import run_part2

    return run_part2(seed=SEED)


def part3() -> dict:
    from src.uci322_dynamic.part3_inverse import part3 as run_p3

    return run_p3()


def part4() -> dict:
    from src.uci308_flow.part4_pinn_autograd import run_part4

    return run_part4()


def bonus() -> dict:
    from src.uci270_drift.bonus_drift import run_bonus

    return run_bonus()


def main() -> None:
    parser = argparse.ArgumentParser(description="EAS SPS PINN Unified Runner")
    parser.add_argument(
        "--part",
        required=True,
        choices=["1", "2", "3", "4", "bonus", "all"],
        help="Which assignment section to execute",
    )
    args = parser.parse_args()

    dispatch = {
        "1": part1,
        "2": part2,
        "3": part3,
        "4": part4,
        "bonus": bonus,
    }
    if args.part == "all":
        out = {k: fn() for k, fn in dispatch.items()}
    else:
        out = dispatch[args.part]()

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
