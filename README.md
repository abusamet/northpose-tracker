<p align="center"><img src="assets/banner.svg" alt="NorthPose Tracker" width="100%"></p>

<h1 align="center">NorthPose Tracker</h1>
<p align="center"><b>Click a few points on any object — track it in 6D. No CAD model, no per-object training.</b></p>

<p align="center">
<img alt="License" src="https://img.shields.io/badge/license-MIT-C9A227">
<img alt="CI" src="https://img.shields.io/github/actions/workflow/status/abusamet/northpose-tracker/ci.yml?branch=main&label=CI">
<img alt="Version" src="https://img.shields.io/badge/version-0.1.0-0A1F44">
<img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-0A1F44">
<img alt="PRs Welcome" src="https://img.shields.io/badge/PRs-welcome-C9A227">
</p>

## Why this exists

Classic 6D pose estimation needs a CAD model or a training set for every new
object. Recent research (e.g. point-based tracking work in the Point2Pose
family) shows a different path: a human clicks a few points on an object in a
depth frame, and the system tracks those points in 3D — through occlusion,
without ever seeing the object before.

NorthPose Tracker is an original, dependency-free Python implementation of
that idea's core geometry and tracking logic, built to be read, tested, and
extended: click-seed segmentation, ICP registration with a Kabsch solver,
Kalman motion prediction, shape-descriptor re-acquisition after occlusion,
multi-object IDs, and voxel mesh accumulation with OBJ export.

> **Honest scope:** this is a research/education prototype. It runs on sparse
> or synthetic point clouds in pure Python. Real-time tracking of dense depth
> streams needs a depth camera (adapter interface included, RealSense-ready)
> and a native/GPU implementation of the hot loops. No accuracy claim is made
> against any benchmark.

## Key features

- 🎯 **Click-to-track** — seed point(s) → region-growing segmentation (spatial hash)
- 🧭 **6D pose** — ICP registration, Kabsch solver (Jacobi eigen SVD), coarse centroid alignment
- 🔮 **Kalman prediction** — constant-velocity filter per object, predicts through occlusion
- 🙈 **Occlusion handling** — partial-visibility detection, `occluded` / `lost` states
- 🔁 **Re-acquisition** — rotation-invariant shape descriptor (radial histogram + covariance eigen) re-identifies the object when it returns, even far from its last position
- 👥 **Multi-object** — stable IDs, gated greedy assignment, new-object discovery
- 🧱 **Mesh building** — voxel accumulation in model frame, OBJ cube-mesh export
- 📷 **Depth adapters** — pinhole back-projection, deterministic `MockDepthCamera`, `RealSenseAdapter` interface (optional `pyrealsense2`, clear error if absent)
- 🧪 **Simulation + evaluation** — synthetic moving/rotating/occluded objects, translation/rotation/trajectory error metrics
- 🎨 **Visualisation** — navy/gold SVG projection of points + trajectory
- 📥 **IO** — XYZ / CSV / JSON point clouds, plane removal, voxel downsampling, outlier removal

## Architecture

<p align="center"><img src="assets/architecture.svg" alt="Architecture" width="100%"></p>

Depth frame → click seed segmentation → ICP/Kabsch 6D pose → Kalman +
multi-object assignment → voxel model accumulation. When an object vanishes,
the Kalman filter predicts its motion; when a cluster reappears, its shape
descriptor is matched against lost tracks before a new ID is created.

## Quick start

Not on PyPI — install from source:

```bash
git clone https://github.com/abusamet/northpose-tracker.git
cd northpose-tracker
PYTHONPATH=src python3 -m northpose_tracker demo
```

The demo simulates an L-shaped object moving and rotating, fully occluded on
frames 5–7, then re-acquired:

```text
"states": ["tracking","tracking","tracking","tracking",
           "occluded","occluded","occluded","reacquired",
           "tracking","tracking","tracking"]
```

More commands:

```bash
PYTHONPATH=src python3 -m northpose_tracker demo --svg track.svg --obj model.obj
PYTHONPATH=src python3 -m northpose_tracker track --frames 12 --kind cylinder
PYTHONPATH=src python3 -m northpose_tracker segment cloud.xyz --seed 0 0 0.8 --radius 0.08
PYTHONPATH=src python3 -m northpose_tracker mesh cloud.xyz --voxel 0.02 --out model.obj
PYTHONPATH=src python3 -m northpose_tracker evaluate --rx 5 --ry -8 --rz 12
```

Library use:

```python
from northpose_tracker import MultiObjectTracker, centroid, simulate_sequence

seq, truth = simulate_sequence(12)            # synthetic frames + ground truth
tracker = MultiObjectTracker()
tracker.add_from_click(seq[0], centroid(seq[0]), radius=0.08)   # the "click"
for frame in seq[1:]:
    print(tracker.update([frame] if frame else []))
print(tracker.summary())
```

## How tracking works

1. **Seed** — the clicked point's connected cluster becomes the object model (centred point set + shape descriptor).
2. **Register** — each new cluster is aligned to the model with ICP; the resulting rigid transform is the 6D pose.
3. **Predict** — a Kalman filter tracks position/velocity, so short occlusions coast on prediction.
4. **Re-acquire** — unmatched clusters are compared by descriptor against occluded/lost tracks first; only genuinely new shapes get new IDs.
5. **Accumulate** — observed surface points are folded back into the model frame voxel grid, gradually completing the mesh.

## Agentic prompts & automation

Ready-to-use prompts live in [`prompts/`](prompts/):
`system_agent.md` (pose-tracking assistant system prompt) and
`automation_workflow.md` (depth-camera capture → track → export workflow).

## Limitations

- Pure-Python brute-force nearest neighbours: fine for hundreds of points, not dense 640×480 depth at 30 fps. Downsample first, or port ICP to NumPy/Open3D/GPU.
- ICP is a local optimiser: large inter-frame rotation or symmetric objects (plain box/cylinder) can converge to a wrong-but-equivalent pose. Centroid alignment + previous-pose seeding mitigate this.
- Descriptor re-acquisition can confuse similarly-shaped objects; tune `reacquire_threshold`.
- RealSense capture requires `pip install pyrealsense2` and hardware; it is an interface, not bundled.

## Roadmap

- NumPy/Open3D accelerated ICP backend (optional dependency)
- FPFH-style local features for stronger re-acquisition
- RGB-D colour descriptor fusion
- Live viewer (Open3D / web) with click-to-seed UI

## Contributing

Issues and PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Run tests with:

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT © 2026 Abu Samet Ibna Haque — see [LICENSE](LICENSE).
