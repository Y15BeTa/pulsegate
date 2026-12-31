"""Command-line entry point for PulseGate (`pulsegate eval` / `pulsegate demo`)."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from pulsegate import eval as eval_mod


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pulsegate", description="PulseGate Personal Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audio-setup", help="Download local multilingual Whisper tiny model outside the repo")
    sub.add_parser("doctor", help="Read-only environment diagnostics (no model calls)")
    p_audio = sub.add_parser("audio-eval", help="Run macOS synthetic speech ASR smoke and failure cases")
    p_audio.add_argument("--output-dir", default="eval_outputs/audio-v2")

    p_eval = sub.add_parser("eval", help="Run offline or budgeted live evaluation benchmark")
    p_eval.add_argument("--check", action="store_true")
    p_eval.add_argument("--live", action="store_true")
    p_eval.add_argument("--model", default="deepseek-flash")
    p_eval.add_argument("--max-calls", type=int, default=80)
    p_eval.add_argument("--max-cost-cny", type=float, default=2.0)
    p_eval.add_argument("--output-dir", default="eval_outputs")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--concurrency", type=int, choices=[1, 2], default=1)
    p_eval.add_argument("--fresh", action="store_true")

    p_demo = sub.add_parser("demo", help="Launch local FastAPI web demo console")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8000)
    p_demo.add_argument("--concurrency", type=int, choices=[1, 2], default=1)
    p_demo.add_argument("--rules-file", help="Optional private JSON rule persistence file (chat/audio are never saved)")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        from pulsegate.doctor import main as doctor_main
        return doctor_main()
    if args.command == "audio-eval":
        from pulsegate.audio_eval import main as audio_main
        return audio_main(["--output-dir", args.output_dir])
    if args.command == "audio-setup":
        from pulsegate.live_audio import prepare_model
        prepare_model()
        return 0
    if args.command == "demo":
        import os
        os.environ["PULSEGATE_CONCURRENCY"] = str(args.concurrency)
        if args.rules_file:
            os.environ["PULSEGATE_RULES_FILE"] = args.rules_file
        uvicorn.run("pulsegate.web:app", host=args.host, port=args.port, reload=False)
        return 0

    eval_argv: list[str] = ["--output-dir", args.output_dir]
    eval_argv.extend(["--seed", str(args.seed), "--concurrency", str(args.concurrency)])
    if args.fresh:
        eval_argv.append("--fresh")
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
