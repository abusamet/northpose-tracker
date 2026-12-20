# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Abu Samet Ibna Haque
"""NorthPose Tracker core: model-free 6D object tracking from point clouds.

Original, standard-library-only prototype inspired by the public idea of
click-to-track 3D objects without a CAD model or per-object training.
It is NOT a copy of any research code. Real-time use needs a depth camera
and, for dense clouds, a GPU/native implementation; this package proves
the geometry, tracking logic, and interfaces on synthetic / sparse data.
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

Vec = tuple[float, float, float]
Mat = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
IDENTITY: Mat = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ZERO: Vec = (0.0, 0.0, 0.0)

# ---------------------------------------------------------------- vectors
def vadd(a: Vec, b: Vec) -> Vec: return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def vsub(a: Vec, b: Vec) -> Vec: return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def vscale(a: Vec, s: float) -> Vec: return (a[0]*s, a[1]*s, a[2]*s)
def vdot(a: Vec, b: Vec) -> float: return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def vcross(a: Vec, b: Vec) -> Vec:
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def vnorm(a: Vec) -> float: return math.sqrt(vdot(a, a))
def vdist(a: Vec, b: Vec) -> float: return vnorm(vsub(a, b))
def vunit(a: Vec) -> Vec:
    n = vnorm(a)
    if n < 1e-12: raise ValueError("zero vector has no direction")
    return vscale(a, 1.0/n)

def centroid(points: Sequence[Vec]) -> Vec:
    if not points: raise ValueError("centroid of empty point cloud")
    s = [0.0, 0.0, 0.0]
    for p in points:
        for i in range(3): s[i] += p[i]
    n = len(points)
    return (s[0]/n, s[1]/n, s[2]/n)

def bounding_box(points: Sequence[Vec]) -> tuple[Vec, Vec]:
    if not points: raise ValueError("bounding box of empty point cloud")
    lo = tuple(min(p[i] for p in points) for i in range(3))
    hi = tuple(max(p[i] for p in points) for i in range(3))
    return lo, hi  # type: ignore[return-value]

def bbox_size(points: Sequence[Vec]) -> Vec:
    lo, hi = bounding_box(points); return vsub(hi, lo)

def downsample(points: Sequence[Vec], voxel: float) -> list[Vec]:
    if voxel <= 0: raise ValueError("voxel must be positive")
    cells: dict[tuple[int,int,int], list[Vec]] = {}
    for p in points:
        key = tuple(math.floor(p[i]/voxel) for i in range(3))
        cells.setdefault(key, []).append(p)  # type: ignore[arg-type]
    return [centroid(v) for _, v in sorted(cells.items())]

def remove_outliers(points: Sequence[Vec], k: int = 4, ratio: float = 2.5) -> list[Vec]:
    """Statistical outlier removal using mean distance to k neighbours."""
    if len(points) <= k: return list(points)
    means = []
    for i, p in enumerate(points):
        d = sorted(vdist(p, q) for j, q in enumerate(points) if j != i)[:k]
        means.append(sum(d)/len(d))
    mu = sum(means)/len(means)
    sd = math.sqrt(sum((m-mu)**2 for m in means)/len(means)) or 1e-12
    return [p for p, m in zip(points, means) if m <= mu + ratio*sd]

# ---------------------------------------------------------------- matrices
def mat_vec(m: Mat, v: Vec) -> Vec:
    return tuple(sum(m[i][j]*v[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]
def mat_mul(a: Mat, b: Mat) -> Mat:
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)) for i in range(3))  # type: ignore[return-value]
def mat_transpose(m: Mat) -> Mat:
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]
def mat_det(m: Mat) -> float:
    return (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
            - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
            + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
def rotation_x(deg: float) -> Mat:
    r = math.radians(deg); c, s = math.cos(r), math.sin(r)
    return ((1,0,0),(0,c,-s),(0,s,c))  # type: ignore[return-value]
def rotation_y(deg: float) -> Mat:
    r = math.radians(deg); c, s = math.cos(r), math.sin(r)
    return ((c,0,s),(0,1,0),(-s,0,c))  # type: ignore[return-value]
def rotation_z(deg: float) -> Mat:
    r = math.radians(deg); c, s = math.cos(r), math.sin(r)
    return ((c,-s,0),(s,c,0),(0,0,1))  # type: ignore[return-value]
def rotation_euler(rx: float, ry: float, rz: float) -> Mat:
    """Intrinsic Z*Y*X Euler rotation, degrees."""
    return mat_mul(rotation_z(rz), mat_mul(rotation_y(ry), rotation_x(rx)))
def rotation_axis_angle(axis: Vec, deg: float) -> Mat:
    x, y, z = vunit(axis); r = math.radians(deg); c, s = math.cos(r), math.sin(r); t = 1-c
    return ((t*x*x+c, t*x*y-s*z, t*x*z+s*y),
            (t*x*y+s*z, t*y*y+c, t*y*z-s*x),
            (t*x*z-s*y, t*y*z+s*x, t*z*z+c))
def transform_points(points: Sequence[Vec], r: Mat, t: Vec) -> list[Vec]:
    return [vadd(mat_vec(r, p), t) for p in points]
def rotation_angle_deg(r: Mat) -> float:
    c = max(-1.0, min(1.0, (r[0][0]+r[1][1]+r[2][2]-1.0)/2.0))
    return math.degrees(math.acos(c))
def is_rotation(r: Mat, tol: float = 1e-6) -> bool:
    prod = mat_mul(r, mat_transpose(r))
    return all(abs(prod[i][j]-(1.0 if i == j else 0.0)) < tol for i in range(3) for j in range(3)) \
        and abs(mat_det(r)-1.0) < tol

def _jacobi_eigen(a_in: list[list[float]], sweeps: int = 100) -> tuple[list[float], list[list[float]]]:
    """Eigen-decomposition of a symmetric matrix. Returns (values, vectors-as-columns)."""
    n = len(a_in); a = [row[:] for row in a_in]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j]**2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-12: break
        for p in range(n-1):
            for q in range(p+1, n):
                if abs(a[p][q]) < 1e-15: continue
                theta = 0.5*math.atan2(2*a[p][q], a[q][q]-a[p][p]) if abs(a[q][q]-a[p][p]) > 1e-15 else math.pi/4
                # choose rotation that zeroes a[p][q]
                diff = a[q][q]-a[p][p]
                t = (math.copysign(1.0, a[p][q])/(abs(diff)/(2*abs(a[p][q])) + math.sqrt(1+(diff/(2*a[p][q]))**2))) if diff != 0 else 1.0
                c = 1.0/math.sqrt(t*t+1); s = t*c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c*akp - s*akq; a[k][q] = s*akp + c*akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c*apk - s*aqk; a[q][k] = s*apk + c*aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c*vkp - s*vkq; v[k][q] = s*vkp + c*vkq
    return [a[i][i] for i in range(n)], v

def kabsch(source: Sequence[Vec], target: Sequence[Vec]) -> tuple[Mat, Vec, float]:
    """Best rigid transform source->target for paired points. Returns (R,t,rmse)."""
    if len(source) != len(target) or len(source) < 3:
        raise ValueError("kabsch needs >=3 paired points")
    cs, ct = centroid(source), centroid(target)
    p = [vsub(x, cs) for x in source]; q = [vsub(x, ct) for x in target]
    # H = sum p q^T
    h = [[sum(p[k][i]*q[k][j] for k in range(len(p))) for j in range(3)] for i in range(3)]
    # SVD of H via eigen of H^T H
    hth = [[sum(h[k][i]*h[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    vals, vecs = _jacobi_eigen(hth)
    order = sorted(range(3), key=lambda i: vals[i], reverse=True)
    v_cols: list[Vec] = []
    u_cols: list[Vec] = []
    for idx in order:
        vc = vunit((vecs[0][idx], vecs[1][idx], vecs[2][idx]))
        v_cols.append(vc)
        hv = tuple(sum(h[i][j]*vc[j] for j in range(3)) for i in range(3))
        sigma = math.sqrt(max(vals[idx], 0.0))
        u_cols.append(vscale(hv, 1.0/sigma) if sigma > 1e-10 else ZERO)  # type: ignore[arg-type]
    # repair degenerate U columns (planar / collinear inputs)
    if vnorm(u_cols[2]) < 0.5:
        u_cols[2] = vunit(vcross(u_cols[0], u_cols[1]))
    if vnorm(u_cols[1]) < 0.5:
        u_cols[1] = vunit(vcross(u_cols[2], u_cols[0]))
    # R = V D U^T, D fixes reflection
    def cols_to_mat(cols: list[Vec]) -> Mat:
        return tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]
    v_mat, u_mat = cols_to_mat(v_cols), cols_to_mat(u_cols)
    d = 1.0 if mat_det(mat_mul(v_mat, mat_transpose(u_mat))) >= 0 else -1.0
    dmat: Mat = ((1,0,0),(0,1,0),(0,0,d))  # type: ignore[assignment]
    r = mat_mul(v_mat, mat_mul(dmat, mat_transpose(u_mat)))
    t = vsub(ct, mat_vec(r, cs))
    rmse = math.sqrt(sum(vdist(vadd(mat_vec(r, s), t), tg)**2 for s, tg in zip(source, target))/len(source))
    return r, t, rmse

@dataclass
class Pose:
    rotation: Mat = IDENTITY
    translation: Vec = ZERO
    rmse: float = 0.0
    def apply(self, points: Sequence[Vec]) -> list[Vec]:
        return transform_points(points, self.rotation, self.translation)
    def compose(self, other: "Pose") -> "Pose":
        """self after other."""
        return Pose(mat_mul(self.rotation, other.rotation),
                    vadd(mat_vec(self.rotation, other.translation), self.translation))
    def inverse(self) -> "Pose":
        rt = mat_transpose(self.rotation)
        return Pose(rt, vscale(mat_vec(rt, self.translation), -1.0))
    def to_dict(self) -> dict:
        return {"rotation": [list(r) for r in self.rotation],
                "translation": list(self.translation), "rmse": self.rmse}

def icp(source: Sequence[Vec], target: Sequence[Vec], max_iter: int = 50,
        tol: float = 1e-7, max_corr_dist: float | None = None,
        init: Pose | None = None) -> Pose:
    """Iterative Closest Point registration of source onto target."""
    if len(source) < 3 or len(target) < 3:
        raise ValueError("icp needs >=3 points on each side")
    # coarse centroid alignment first: ICP is a local optimiser and needs
    # a starting guess within roughly one point-spacing of the truth
    pose = init or Pose(IDENTITY, vsub(centroid(target), centroid(source)))
    prev = float("inf")
    for _ in range(max_iter):
        moved = pose.apply(source)
        pairs_s, pairs_t = [], []
        for m, orig in zip(moved, source):
            j = min(range(len(target)), key=lambda k: vdist(m, target[k]))
            if max_corr_dist is None or vdist(m, target[j]) <= max_corr_dist:
                pairs_s.append(m); pairs_t.append(target[j])
        if len(pairs_s) < 3: break
        dr, dt, rmse = kabsch(pairs_s, pairs_t)
        pose = Pose(dr, dt, rmse).compose(pose); pose.rmse = rmse
        if abs(prev-rmse) < tol: break
        prev = rmse
    return pose

# ---------------------------------------------------------------- IO
def parse_xyz(text: str) -> list[Vec]:
    pts = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"): continue
        parts = line.replace(",", " ").split()
        if len(parts) < 3: raise ValueError(f"bad XYZ line: {line!r}")
        pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
    return pts

def parse_csv_points(text: str) -> list[Vec]:
    rows = list(csv.reader(io.StringIO(text.strip())))
    if not rows: return []
    start = 1 if any(not _is_float(c) for c in rows[0][:3]) else 0
    return [(float(r[0]), float(r[1]), float(r[2])) for r in rows[start:] if len(r) >= 3]

def _is_float(s: str) -> bool:
    try: float(s); return True
    except ValueError: return False

def parse_json_points(text: str) -> list[Vec]:
    data = json.loads(text)
    if isinstance(data, dict): data = data.get("points", [])
    pts = []
    for item in data:
        if isinstance(item, dict): pts.append((float(item["x"]), float(item["y"]), float(item["z"])))
        else: pts.append((float(item[0]), float(item[1]), float(item[2])))
    return pts

def load_point_cloud(path: str | Path) -> list[Vec]:
    p = Path(path); text = p.read_text(encoding="utf-8")
    ext = p.suffix.lower()
    if ext == ".json": return parse_json_points(text)
    if ext == ".csv": return parse_csv_points(text)
    return parse_xyz(text)

def dump_xyz(points: Sequence[Vec]) -> str:
    return "\n".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in points) + "\n"

# ---------------------------------------------------------------- segmentation
def nearest_point(points: Sequence[Vec], query: Vec) -> tuple[int, Vec, float]:
    if not points: raise ValueError("no points")
    i = min(range(len(points)), key=lambda k: vdist(points[k], query))
    return i, points[i], vdist(points[i], query)

def segment_from_seed(points: Sequence[Vec], seed: Vec, radius: float = 0.05,
                      max_points: int | None = None) -> list[Vec]:
    """Region growing from the point nearest a clicked seed (click-to-track)."""
    if radius <= 0: raise ValueError("radius must be positive")
    start, _, _ = nearest_point(points, seed)
    seen = {start}; stack = [start]
    # spatial hash for neighbour lookup
    grid: dict[tuple[int,int,int], list[int]] = {}
    for i, p in enumerate(points):
        grid.setdefault(tuple(math.floor(p[k]/radius) for k in range(3)), []).append(i)  # type: ignore[arg-type]
    while stack:
        i = stack.pop(); p = points[i]
        cell = tuple(math.floor(p[k]/radius) for k in range(3))
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    for j in grid.get((cell[0]+dx, cell[1]+dy, cell[2]+dz), []):
                        if j not in seen and vdist(p, points[j]) <= radius:
                            seen.add(j); stack.append(j)
        if max_points and len(seen) >= max_points: break
    return [points[i] for i in sorted(seen)]

def segment_from_seeds(points: Sequence[Vec], seeds: Sequence[Vec], radius: float = 0.05) -> list[Vec]:
    """Union of region growing from several clicked points on one object."""
    out: list[Vec] = []; seen: set[Vec] = set()
    for s in seeds:
        for p in segment_from_seed(points, s, radius):
            if p not in seen: seen.add(p); out.append(p)
    return out

def cluster_points(points: Sequence[Vec], radius: float = 0.05, min_size: int = 3) -> list[list[Vec]]:
    remaining = list(points); clusters = []
    while remaining:
        seg = segment_from_seed(remaining, remaining[0], radius)
        seg_set = set(seg)
        remaining = [p for p in remaining if p not in seg_set]
        if len(seg) >= min_size: clusters.append(seg)
    return sorted(clusters, key=len, reverse=True)

def remove_plane(points: Sequence[Vec], normal: Vec = (0,0,1), offset: float = 0.0,
                 tol: float = 0.01) -> list[Vec]:
    """Drop points on a known support plane (e.g. table) before segmenting."""
    n = vunit(normal)
    return [p for p in points if abs(vdot(n, p)-offset) > tol]

# ---------------------------------------------------------------- descriptor
def covariance(points: Sequence[Vec]) -> list[list[float]]:
    c = centroid(points); n = len(points)
    return [[sum((p[i]-c[i])*(p[j]-c[j]) for p in points)/n for j in range(3)] for i in range(3)]

def shape_descriptor(points: Sequence[Vec], bins: int = 8) -> tuple[float, ...]:
    """Rotation/translation invariant descriptor for re-acquisition."""
    if len(points) < 3: raise ValueError("descriptor needs >=3 points")
    c = centroid(points)
    radii = [vdist(p, c) for p in points]
    rmax = max(radii) or 1.0
    hist = [0.0]*bins
    for r in radii: hist[min(bins-1, int(r/rmax*bins))] += 1
    hist = [h/len(points) for h in hist]
    vals, _ = _jacobi_eigen(covariance(points))
    eig = sorted((max(v, 0.0) for v in vals), reverse=True)
    esum = sum(eig) or 1.0
    eig_n = [e/esum for e in eig]
    mean_r = sum(radii)/len(radii)
    radial = [mean_r/rmax, min(radii)/rmax,
              math.sqrt(sum((r-mean_r)**2 for r in radii)/len(radii))/rmax]
    return tuple(hist + eig_n + radial)

def descriptor_distance(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b): raise ValueError("descriptor length mismatch")
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))

def descriptor_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    return 1.0/(1.0+descriptor_distance(a, b))

# ---------------------------------------------------------------- Kalman
class KalmanFilter:
    """Constant-velocity Kalman filter over 3D position (6D state)."""
    def __init__(self, position: Vec, process_noise: float = 1e-4, measure_noise: float = 1e-4):
        self.x = list(position) + [0.0, 0.0, 0.0]
        self.P = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
        self.q = process_noise; self.r = measure_noise
    @property
    def position(self) -> Vec: return (self.x[0], self.x[1], self.x[2])
    @property
    def velocity(self) -> Vec: return (self.x[3], self.x[4], self.x[5])
    def predict(self, dt: float = 1.0) -> Vec:
        for i in range(3): self.x[i] += self.x[i+3]*dt
        # P = F P F^T + Q, F = I with dt on velocity coupling
        F = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
        for i in range(3): F[i][i+3] = dt
        self.P = _mat6_add(_mat6_mul(_mat6_mul(F, self.P), _mat6_t(F)),
                           [[self.q if i == j else 0.0 for j in range(6)] for i in range(6)])
        return self.position
    def update(self, measurement: Vec) -> Vec:
        # H selects position; S = P[:3,:3] + rI ; K = P H^T S^-1 (3x3 inverse)
        S = [[self.P[i][j] + (self.r if i == j else 0.0) for j in range(3)] for i in range(3)]
        S_inv = _inv3(S)
        K = [[sum(self.P[i][k]*S_inv[k][j] for k in range(3)) for j in range(3)] for i in range(6)]
        innov = [measurement[i]-self.x[i] for i in range(3)]
        for i in range(6): self.x[i] += sum(K[i][j]*innov[j] for j in range(3))
        # P = (I - K H) P
        KH = [[K[i][j] if j < 3 else 0.0 for j in range(6)] for i in range(6)]
        I_KH = [[(1.0 if i == j else 0.0)-KH[i][j] for j in range(6)] for i in range(6)]
        self.P = _mat6_mul(I_KH, self.P)
        return self.position

def _mat6_mul(a, b): return [[sum(a[i][k]*b[k][j] for k in range(6)) for j in range(6)] for i in range(6)]
def _mat6_t(a): return [[a[j][i] for j in range(6)] for i in range(6)]
def _mat6_add(a, b): return [[a[i][j]+b[i][j] for j in range(6)] for i in range(6)]
def _inv3(m: list[list[float]]) -> list[list[float]]:
    det = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
           + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    if abs(det) < 1e-15: raise ValueError("singular matrix")
    cof = [[(m[(i+1)%3][(j+1)%3]*m[(i+2)%3][(j+2)%3]-m[(i+1)%3][(j+2)%3]*m[(i+2)%3][(j+1)%3])
            for j in range(3)] for i in range(3)]
    return [[cof[j][i]/det for j in range(3)] for i in range(3)]

# ---------------------------------------------------------------- voxel mesh
class VoxelModel:
    """Accumulates observed points into a voxel model; exports OBJ cubes."""
    def __init__(self, voxel: float = 0.02):
        if voxel <= 0: raise ValueError("voxel must be positive")
        self.voxel = voxel
        self.cells: dict[tuple[int,int,int], list[Vec]] = {}
    def add_points(self, points: Sequence[Vec]) -> int:
        new = 0
        for p in points:
            key = tuple(math.floor(p[i]/self.voxel) for i in range(3))
            if key not in self.cells: new += 1
            self.cells.setdefault(key, []).append(p)  # type: ignore[arg-type]
        return new
    def centers(self) -> list[Vec]:
        return [centroid(v) for _, v in sorted(self.cells.items())]
    def __len__(self) -> int: return len(self.cells)
    def coverage(self) -> float:
        return len(self.cells)*self.voxel**3
    def to_obj(self) -> str:
        lines = ["# NorthPose Tracker voxel model",
                 "# Copyright (c) 2026 Abu Samet Ibna Haque"]
        h = self.voxel/2.0; offset = 1
        faces = [(0,1,2,3),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(0,3,7,4)]
        for c in self.centers():
            for dx, dy, dz in [(-h,-h,-h),(h,-h,-h),(h,h,-h),(-h,h,-h),
                               (-h,-h,h),(h,-h,h),(h,h,h),(-h,h,h)]:
                lines.append(f"v {c[0]+dx:.6f} {c[1]+dy:.6f} {c[2]+dz:.6f}")
            for f in faces:
                lines.append("f " + " ".join(str(offset+i) for i in f))
            offset += 8
        return "\n".join(lines) + "\n"

# ---------------------------------------------------------------- tracker
@dataclass
class Track:
    track_id: int
    model_points: list[Vec]
    descriptor: tuple[float, ...]
    pose: Pose = field(default_factory=Pose)
    kalman: KalmanFilter | None = None
    state: str = "tracking"  # tracking | occluded | lost | reacquired
    missed: int = 0
    age: int = 0
    trajectory: list[Vec] = field(default_factory=list)
    voxel_model: VoxelModel = field(default_factory=VoxelModel)
    @property
    def position(self) -> Vec: return centroid(self.pose.apply(self.model_points))

class MultiObjectTracker:
    """Click-seeded multi-object 6D tracker with occlusion re-acquisition."""
    def __init__(self, max_missed: int = 30, reacquire_threshold: float = 0.25,
                 gate_distance: float = 0.5, occlusion_fraction: float = 0.35):
        self.tracks: dict[int, Track] = {}
        self._next_id = 1
        self.max_missed = max_missed
        self.reacquire_threshold = reacquire_threshold
        self.gate_distance = gate_distance
        self.occlusion_fraction = occlusion_fraction
        self.frame = 0

    def add_object(self, points: Sequence[Vec]) -> Track:
        if len(points) < 3: raise ValueError("object needs >=3 points")
        c = centroid(points)
        model = [vsub(p, c) for p in points]
        track = Track(self._next_id, model, shape_descriptor(points),
                      Pose(IDENTITY, c), KalmanFilter(c))
        track.trajectory.append(c); track.voxel_model.add_points(model)
        self.tracks[track.track_id] = track; self._next_id += 1
        return track

    def add_from_click(self, frame: Sequence[Vec], click: Vec, radius: float = 0.05) -> Track:
        return self.add_object(segment_from_seed(frame, click, radius))

    def predict_all(self, dt: float = 1.0) -> dict[int, Vec]:
        return {tid: t.kalman.predict(dt) for tid, t in self.tracks.items() if t.kalman}

    def update(self, observations: Sequence[Sequence[Vec]]) -> dict[int, str]:
        """Assign observed clusters to tracks; returns {track_id: state}."""
        self.frame += 1
        obs = [list(o) for o in observations if len(o) >= 3]
        predicted = self.predict_all()
        # candidate assignments, greedy by cost
        cands = []
        for tid, track in self.tracks.items():
            for oi, o in enumerate(obs):
                dc = vdist(predicted.get(tid, track.position), centroid(o))
                dd = descriptor_distance(track.descriptor, shape_descriptor(o))
                reacquiring = track.state in ("occluded", "lost")
                if dc <= self.gate_distance or (reacquiring and dd <= self.reacquire_threshold):
                    cands.append((dc + 2.0*dd, tid, oi))
        cands.sort()
        used_t, used_o, assigned = set(), set(), {}
        for _, tid, oi in cands:
            if tid in used_t or oi in used_o: continue
            used_t.add(tid); used_o.add(oi); assigned[tid] = oi
        result: dict[int, str] = {}
        for tid, track in list(self.tracks.items()):
            track.age += 1
            if tid in assigned:
                o = obs[assigned[tid]]
                was_lost = track.state in ("occluded", "lost")
                pose = icp(track.model_points, o, init=Pose(track.pose.rotation, centroid(o)))
                track.pose = pose
                if track.kalman: track.kalman.update(centroid(o))
                track.trajectory.append(centroid(o))
                # accumulate newly seen surface in model frame
                track.voxel_model.add_points(pose.inverse().apply(o))
                frac = len(o)/max(len(track.model_points), 1)
                track.state = "reacquired" if was_lost else ("occluded" if frac < self.occlusion_fraction else "tracking")
                track.missed = 0
            else:
                track.missed += 1
                track.state = "lost" if track.missed > self.max_missed else "occluded"
                if track.kalman: track.trajectory.append(track.kalman.position)
            result[tid] = track.state
        # unassigned observations become new objects only if clearly new shape
        for oi, o in enumerate(obs):
            if oi not in used_o:
                desc = shape_descriptor(o)
                if all(descriptor_distance(desc, t.descriptor) > self.reacquire_threshold
                       for t in self.tracks.values()):
                    nt = self.add_object(o); result[nt.track_id] = "tracking"
        return result

    def update_frame(self, frame: Sequence[Vec], radius: float = 0.05) -> dict[int, str]:
        return self.update(cluster_points(frame, radius))

    def summary(self) -> list[dict]:
        return [{"id": t.track_id, "state": t.state, "age": t.age, "missed": t.missed,
                 "position": list(t.position), "trajectory_points": len(t.trajectory),
                 "voxels": len(t.voxel_model)} for t in self.tracks.values()]

# ---------------------------------------------------------------- depth adapters
@dataclass
class DepthFrame:
    points: list[Vec]
    timestamp: float = 0.0
    source: str = "mock"
    width: int = 0
    height: int = 0

def depth_image_to_points(depth: Sequence[Sequence[float]], fx: float, fy: float,
                          cx: float, cy: float, scale: float = 1.0) -> list[Vec]:
    """Pinhole back-projection of a depth image (metres after scale)."""
    pts = []
    for v, row in enumerate(depth):
        for u, d in enumerate(row):
            z = d*scale
            if z <= 0: continue
            pts.append(((u-cx)*z/fx, (v-cy)*z/fy, z))
    return pts

class MockDepthCamera:
    """Deterministic synthetic depth camera for demos/tests."""
    def __init__(self, seed: int = 7): self.rng = random.Random(seed); self.t = 0
    def capture(self, objects: Sequence[Sequence[Vec]], noise: float = 0.0) -> DepthFrame:
        pts: list[Vec] = []
        for obj in objects:
            for p in obj:
                pts.append(tuple(p[i] + (self.rng.gauss(0, noise) if noise else 0.0) for i in range(3)))  # type: ignore[arg-type]
        self.t += 1
        return DepthFrame(pts, float(self.t), "mock")

class RealSenseAdapter:
    """Interface for Intel RealSense via optional pyrealsense2 (not bundled).

    Importing this class never requires the SDK; calling capture() without
    it raises a clear, actionable error instead of failing obscurely.
    """
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        self.width, self.height, self.fps = width, height, fps
        self._pipeline = None
    def available(self) -> bool:
        try:
            import pyrealsense2  # noqa: F401
            return True
        except ImportError:
            return False
    def capture(self) -> DepthFrame:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 not installed: pip install pyrealsense2 and connect a "
                "RealSense camera, or use MockDepthCamera for simulation") from exc
        if self._pipeline is None:
            self._pipeline = rs.pipeline(); cfg = rs.config()
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            self._pipeline.start(cfg)
        frames = self._pipeline.wait_for_frames()
        depth = frames.get_depth_frame()
        intr = depth.profile.as_video_stream_profile().intrinsics
        pts = []
        for v in range(self.height):
            for u in range(self.width):
                z = depth.get_distance(u, v)
                if z > 0:
                    pts.append(((u-intr.ppx)*z/intr.fx, (v-intr.ppy)*z/intr.fy, z))
        return DepthFrame(pts, 0.0, "realsense", self.width, self.height)

# ---------------------------------------------------------------- simulation
def synthetic_object(kind: str = "box", size: float = 0.2, step: float = 0.04) -> list[Vec]:
    """Deterministic surface points of a box / L-shape / cylinder-ish object."""
    pts: list[Vec] = []
    n = max(2, int(size/step))
    coords = [-size/2 + size*i/(n-1) for i in range(n)] if n > 1 else [0.0]
    if kind == "box":
        for x in coords:
            for y in coords:
                pts.append((x, y, size/2)); pts.append((x, y, -size/2))
        for x in coords:
            for z in coords:
                pts.append((x, size/2, z)); pts.append((x, -size/2, z))
        for y in coords:
            for z in coords:
                pts.append((size/2, y, z)); pts.append((-size/2, y, z))
    elif kind == "lshape":
        for x in coords:
            for y in coords[: max(2, n//2)]:
                pts.append((x, y-size/4, 0.0))
        for y in coords:
            for x in coords[: max(2, n//2)]:
                pts.append((x-size/4, y, 0.02))
    elif kind == "cylinder":
        for zi in range(n):
            z = -size/2 + size*zi/(n-1)
            for ai in range(16):
                a = 2*math.pi*ai/16
                pts.append((size/2*math.cos(a), size/2*math.sin(a), z))
    else:
        raise ValueError(f"unknown synthetic object: {kind}")
    # de-duplicate, keep order
    seen, out = set(), []
    for p in pts:
        key = tuple(round(c, 6) for c in p)
        if key not in seen: seen.add(key); out.append(p)
    c = centroid(out)
    return [vsub(p, c) for p in out]

def simulate_sequence(frames: int = 12, occluded: Iterable[int] = (5, 6, 7),
                      kind: str = "lshape") -> tuple[list[list[Vec]], list[Pose]]:
    """Moving + rotating object, fully hidden on occluded frames."""
    model = synthetic_object(kind)
    occ = set(occluded); seq, truth = [], []
    for f in range(frames):
        r = rotation_euler(0, 0, f*6.0)
        t = (0.03*f, 0.01*f, 0.8)
        pose = Pose(r, t); truth.append(pose)
        seq.append([] if f in occ else pose.apply(model))
    return seq, truth

def run_demo(frames: int = 12) -> dict:
    seq, truth = simulate_sequence(frames)
    tracker = MultiObjectTracker()
    first = seq[0]
    tracker.add_from_click(first, centroid(first), radius=0.08)
    states = []
    for frame in seq[1:]:
        states.append(tracker.update([frame] if frame else []))
    track = next(iter(tracker.tracks.values()))
    err = evaluate_pose(track.pose, truth[-1])
    return {"frames": frames, "states": [list(s.values())[0] for s in states],
            "final_position": list(track.position),
            "truth_position": list(truth[-1].translation),
            "trajectory_points": len(track.trajectory),
            "voxels": len(track.voxel_model), "error": err,
            "summary": tracker.summary()}

# ---------------------------------------------------------------- evaluation
def evaluate_pose(estimated: Pose, truth: Pose) -> dict:
    terr = vdist(estimated.translation, truth.translation)
    rel = mat_mul(mat_transpose(truth.rotation), estimated.rotation)
    return {"translation_error_m": terr, "rotation_error_deg": rotation_angle_deg(rel)}

def evaluate_trajectory(estimated: Sequence[Vec], truth: Sequence[Vec]) -> dict:
    if not estimated or not truth: raise ValueError("empty trajectory")
    n = min(len(estimated), len(truth))
    errs = [vdist(estimated[i], truth[i]) for i in range(n)]
    return {"points": n, "mean_error_m": sum(errs)/n, "max_error_m": max(errs),
            "rmse_m": math.sqrt(sum(e*e for e in errs)/n)}

def add_noise(points: Sequence[Vec], sigma: float, seed: int = 1) -> list[Vec]:
    rng = random.Random(seed)
    return [tuple(p[i]+rng.gauss(0, sigma) for i in range(3)) for p in points]  # type: ignore[return-value]

def occlude(points: Sequence[Vec], keep_fraction: float, seed: int = 1) -> list[Vec]:
    """Keep a contiguous slice (simulates a hand covering part of the object)."""
    if not 0 < keep_fraction <= 1: raise ValueError("keep_fraction in (0,1]")
    ordered = sorted(points, key=lambda p: p[0])
    return ordered[: max(3, int(len(ordered)*keep_fraction))]

# ---------------------------------------------------------------- visualisation
def render_svg(points: Sequence[Vec], trajectory: Sequence[Vec] = (),
               title: str = "NorthPose Tracker", size: int = 640) -> str:
    """Navy/gold XY projection SVG of points + trajectory."""
    allpts = list(points) + list(trajectory) or [(0,0,0),(1,1,0)]
    lo, hi = bounding_box(allpts)
    span = max(hi[0]-lo[0], hi[1]-lo[1], 1e-6)
    def proj(p: Vec) -> tuple[float, float]:
        x = 40 + (p[0]-lo[0])/span*(size-80)
        y = size-40 - (p[1]-lo[1])/span*(size-80)
        return x, y
    dots = "\n".join(f'<circle cx="{proj(p)[0]:.1f}" cy="{proj(p)[1]:.1f}" r="3" fill="#C9A227" opacity="0.85"/>'
                     for p in points)
    path = ""
    if len(trajectory) > 1:
        d = "M " + " L ".join(f"{proj(p)[0]:.1f} {proj(p)[1]:.1f}" for p in trajectory)
        path = f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="2.5"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            f'viewBox="0 0 {size} {size}"><rect width="100%" height="100%" fill="#0A1F44"/>'
            f'<text x="24" y="34" fill="#C9A227" font-family="sans-serif" font-size="20">{title}</text>'
            f'{dots}{path}</svg>\n')
