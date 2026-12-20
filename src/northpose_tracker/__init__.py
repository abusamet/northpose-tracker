# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Abu Samet Ibna Haque
"""NorthPose Tracker — model-free 6D object tracking from point clouds."""
from .core import (  # noqa: F401
    DepthFrame, KalmanFilter, MockDepthCamera, MultiObjectTracker, Pose,
    RealSenseAdapter, Track, VoxelModel, cluster_points, descriptor_distance,
    evaluate_pose, evaluate_trajectory, icp, kabsch, load_point_cloud,
    render_svg, run_demo, segment_from_seed, shape_descriptor, simulate_sequence,
    synthetic_object,
)
__version__ = "0.1.0"
__author__ = "Abu Samet Ibna Haque"
