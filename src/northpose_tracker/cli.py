# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Abu Samet Ibna Haque
"""Command line interface: demo | segment | track | mesh | evaluate."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .core import (MultiObjectTracker, Pose, VoxelModel, centroid, evaluate_pose,
                   load_point_cloud, render_svg, rotation_euler, run_demo,
                   segment_from_seed, simulate_sequence, synthetic_object,
                   transform_points)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="northpose-tracker",
        description="Model-free 6D object tracking from point clouds (stdlib prototype)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="synthetic moving + occluded object demo")
    d.add_argument("--frames", type=int, default=12)
    d.add_argument("--svg", help="write trajectory SVG to this path")
    d.add_argument("--obj", help="write accumulated voxel mesh OBJ to this path")
    s = sub.add_parser("segment", help="click-seed segmentation of a point cloud file")
    s.add_argument("file"); s.add_argument("--seed", nargs=3, type=float, required=True)
    s.add_argument("--radius", type=float, default=0.05)
    t = sub.add_parser("track", help="track a synthetic object through occlusion")
    t.add_argument("--frames", type=int, default=12); t.add_argument("--kind", default="lshape")
    m = sub.add_parser("mesh", help="build voxel mesh OBJ from a point cloud file")
    m.add_argument("file"); m.add_argument("--voxel", type=float, default=0.02)
    m.add_argument("--out", default="model.obj")
    e = sub.add_parser("evaluate", help="pose error for a known synthetic transform")
    e.add_argument("--rx", type=float, default=5); e.add_argument("--ry", type=float, default=-8)
    e.add_argument("--rz", type=float, default=12)
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        result = run_demo(args.frames)
        print(json.dumps(result, indent=2))
        if args.svg or args.obj:
            seq, _ = simulate_sequence(args.frames)
            tracker = MultiObjectTracker()
            tracker.add_from_click(seq[0], centroid(seq[0]), radius=0.08)
            for frame in seq[1:]:
                tracker.update([frame] if frame else [])
            track = next(iter(tracker.tracks.values()))
            if args.svg:
                Path(args.svg).write_text(render_svg(seq[-1], track.trajectory), encoding="utf-8")
                print(f"wrote {args.svg}", file=sys.stderr)
            if args.obj:
                Path(args.obj).write_text(track.voxel_model.to_obj(), encoding="utf-8")
                print(f"wrote {args.obj}", file=sys.stderr)
    elif args.cmd == "segment":
        pts = load_point_cloud(args.file)
        seg = segment_from_seed(pts, tuple(args.seed), args.radius)  # type: ignore[arg-type]
        print(json.dumps({"input_points": len(pts), "segment_points": len(seg),
                          "centroid": list(centroid(seg)) if seg else None}, indent=2))
    elif args.cmd == "track":
        seq, truth = simulate_sequence(args.frames, kind=args.kind)
        tracker = MultiObjectTracker()
        tracker.add_from_click(seq[0], centroid(seq[0]), radius=0.08)
        for frame in seq[1:]:
            print(json.dumps(tracker.update([frame] if frame else [])))
        print(json.dumps(tracker.summary(), indent=2))
    elif args.cmd == "mesh":
        pts = load_point_cloud(args.file)
        vm = VoxelModel(args.voxel); vm.add_points(pts)
        Path(args.out).write_text(vm.to_obj(), encoding="utf-8")
        print(json.dumps({"points": len(pts), "voxels": len(vm), "obj": args.out}, indent=2))
    elif args.cmd == "evaluate":
        from .core import icp
        model = synthetic_object("lshape")
        truth = Pose(rotation_euler(args.rx, args.ry, args.rz), (0.3, 0.1, 0.8))
        est = icp(model, truth.apply(model))
        print(json.dumps({"rmse": est.rmse, **evaluate_pose(est, truth)}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
