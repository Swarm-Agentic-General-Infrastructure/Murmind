"""python -m murmind.export run.mrec --usd run.usd --rerun run.rrd [--stride 2]"""

import argparse

from murmind.recording import Recording


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m murmind.export")
    ap.add_argument("recording")
    ap.add_argument("--usd", help="output .usd/.usdc/.usda")
    ap.add_argument("--rerun", help="output .rrd")
    ap.add_argument("--stride", type=int, default=1, help="keep every k-th frame")
    args = ap.parse_args()
    rec = Recording(args.recording)
    print(f"{args.recording}: {rec.n_agents} agents, {rec.n_frames} frames at {rec.fps:g} fps")
    if args.usd:
        from murmind.export.usd import to_usd
        print("wrote", to_usd(rec, args.usd, stride=args.stride))
    if args.rerun:
        from murmind.export.rerun import to_rerun
        print("wrote", to_rerun(rec, args.rerun, stride=args.stride))


if __name__ == "__main__":
    main()
