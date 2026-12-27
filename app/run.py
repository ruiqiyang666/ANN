"""Start the local Phase2 dashboard with optional external artifacts."""

import sys

sys.dont_write_bytecode = True
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Phase2 local dashboard")
    parser.add_argument("command", choices=["serve"])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Local artifact directory (excluded from Git)",
    )
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--demo", action="store_true", help="Open the model launch presentation at /")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Serve the unified dashboard at / and open its realtime view through the launch stage",
    )
    parser.add_argument("--index-output", type=Path, help="Separate writable instrument index from model artifacts")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        choices=["127.0.0.1", "0.0.0.0"],
        help="Bind address; use 0.0.0.0 inside a container with loopback-only port publishing",
    )
    parser.add_argument(
        "--real-data",
        type=Path,
        help="Read-only local instrument CSV directory; auto-discovers Real-time Data",
    )
    parser.add_argument(
        "--real28",
        type=Path,
        help="Read-only exported bundle of the real 28-input model with its recorded replay rows",
    )
    parser.add_argument(
        "--electrode",
        type=Path,
        help="Read-only exported bundle of the electrode end-of-life GRU; shown beside --real28 on the same replay",
    )
    parser.add_argument(
        "--life",
        type=Path,
        help="Read-only exported bundle of the electrode life-and-warning model (v3); shown beside --real28 on the same replay",
    )
    parser.add_argument(
        "--survival",
        type=Path,
        help="Read-only exported bundle of the electrode survival models (v4: trees, GRU network, fusion); same replay as --real28",
    )
    parser.add_argument(
        "--research",
        type=Path,
        help="Read-only ledger of the v5 / v6 research candidates (recorded held-out predictions); same replay as --real28",
    )
    args = parser.parse_args()
    if args.demo and args.port in (18765, 18766, 18781):
        parser.error("The demo needs an independent port; use 18769, not a production or retired port")
    if args.suite and args.port in (18765, 18766, 18769, 18781):
        parser.error("The suite needs its own port, separate from production, the demo and retired ports")
    if args.real28 is not None and not (args.demo or args.suite):
        parser.error("--real28 is an experimental replay for the independent demo or suite only")
    if args.real28 is not None and not (args.real28 / "manifest.json").is_file():
        parser.error(f"--real28 has no manifest.json: {args.real28}")
    if args.electrode is not None and args.real28 is None:
        parser.error("--electrode replays on the recorded rows of --real28 and needs it")
    if args.electrode is not None and not (args.electrode / "manifest.json").is_file():
        parser.error(f"--electrode has no manifest.json: {args.electrode}")
    if args.life is not None and args.real28 is None:
        parser.error("--life replays on the recorded rows of --real28 and needs it")
    if args.life is not None and not (args.life / "manifest.json").is_file():
        parser.error(f"--life has no manifest.json: {args.life}")
    if args.survival is not None and args.real28 is None:
        parser.error("--survival replays on the recorded rows of --real28 and needs it")
    if args.survival is not None and not (args.survival / "manifest.json").is_file():
        parser.error(f"--survival has no manifest.json: {args.survival}")
    if args.research is not None and args.real28 is None:
        parser.error("--research replays on the recorded rows of --real28 and needs it")
    if args.research is not None and not (args.research / "manifest.json").is_file():
        parser.error(f"--research has no manifest.json: {args.research}")
    import torch

    torch.set_num_threads(4)
    import uvicorn
    from server import create_app

    uvicorn.run(
        create_app(
            args.output, real_data=args.real_data, demo=args.demo, index_output=args.index_output,
            real28=args.real28, suite=args.suite, electrode=args.electrode, life=args.life, survival=args.survival, research=args.research,
        ),
        host=args.host,
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
