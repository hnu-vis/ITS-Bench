"""ITSF benchmark entry point."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from utils.args import get_args


def main() -> None:
    args = get_args()

    from exp import ExpLongTermForecasting
    from utils.tools import set_seed

    set_seed(int(args.seed))

    setting = "_".join(
        [
            args.model_id,
            args.model or "no_model",
            args.data,
            f"sl{args.seq_len}",
            f"pl{args.pred_len}",
            args.collate_mode,
        ]
    )

    exp = ExpLongTermForecasting(args)
    if args.is_training:
        exp.train(setting)
        if args.benchmark_eval:
            exp.benchmark_test(setting, test=1)
        else:
            exp.test(setting, test=1)
    else:
        if args.benchmark_eval:
            exp.benchmark_test(setting, test=1)
        else:
            exp.test(setting, test=1)


if __name__ == "__main__":
    main()
