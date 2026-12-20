# Research notes — NorthPose Tracker

## The idea (from the reel)

A short-form video showed MIT-style point-based 3D tracking: click points on
an object in a camera view and the system tracks the object in 3D — no 3D
model, no per-object training — including re-acquiring it after occlusion and
building up its shape over time. This repo implements that concept from
scratch; no code, assets, or text were copied from the video or any paper's
reference implementation.

## Background concepts used

- **6D pose estimation** — estimating an object's 3D rotation + translation.
  Model-based methods need CAD; model-free methods register observed points.
- **ICP (Iterative Closest Point)** — Besl & McKay, 1992. Alternates nearest
  neighbour correspondence with rigid alignment. Local optimiser; needs a
  decent initial guess (we add centroid alignment + previous-pose seeding).
- **Kabsch algorithm** — Kabsch, 1976. Optimal rigid transform for paired
  points via SVD of the cross-covariance matrix. Here the SVD is computed
  with a Jacobi eigen-decomposition (stdlib only), with reflection correction.
- **Kalman filter** — constant-velocity motion model for prediction through
  occlusion and gating of assignments.
- **Shape descriptors** — rotation-invariant summaries (radial distance
  histogram, covariance eigenvalues) for re-identifying an object after it
  disappears, in the spirit of global point-cloud descriptors.
- **Voxel accumulation** — folding observations into a model-frame voxel
  grid to build a mesh (OBJ export) of a never-before-seen object.
- **Point-based tracking research** — recent work (Point2Pose family and
  related point-tracking papers) demonstrates click-seeded, model-free
  tracking with learned point features. This prototype replaces learned
  features with classical geometry so it runs anywhere with zero dependencies.

## Design choices

- Pure standard library: the geometry is the product; anyone can read it.
- Deterministic simulation (moving + rotating + occluded synthetic object)
  so tracking, occlusion, and re-acquisition are testable in CI without a
  camera.
- Depth-camera adapter interface with a mock implementation; RealSense is
  optional and fails with an actionable message when the SDK is absent.

## Honest limits

Real-time dense tracking needs a depth camera and GPU/native acceleration.
Symmetric objects have pose ambiguity. Descriptor matching can confuse
similar shapes. This is a prototype for learning and extension, not a
benchmarked replacement for learned 6D pose systems.
