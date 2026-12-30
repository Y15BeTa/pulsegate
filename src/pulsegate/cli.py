"""Command-line entry point for PulseGate (`pulsegate eval` / `pulsegate demo`)."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from pulsegate import eval as eval_mod


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pulsegate", description="PulseGate Personal Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Run offline or budgeted live evaluation benchmark")
    p_eval.add_argument("--check", action="store_true")
    p_eval.add_argument("--live", action="store_true")
    p_eval.add_argument("--model", default="deepseek-flash")
    p_eval.add_argument("--max-calls", type=int, default=80)
    p_eval.add_argument("--max-cost-cny", type=float, default=2.0)
    p_eval.add_argument("--output-dir", default="eval_outputs")

    p_demo = sub.add_parser("demo", help="Launch local FastAPI web demo console")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "demo":
        uvicorn.run("pulsegate.web:app", host=args.host, port=args.port, reload=False)
        return 0

    eval_argv: list[str] = ["--output-dir", args.output_dir]
    if args.check:
        eval_argv.append("--check")
    if args.live:
        eval_argv.extend(
            [
                "--live",
                "--model",
                args.model,
                "--max-calls",
                str(args.max_calls),
                "--max-cost-cny",
                str(args.max_cost_cny),
            ]
        )
    return eval_mod.main(eval_argv)


if __name__ == "__main__":
    sys.exit(main())
