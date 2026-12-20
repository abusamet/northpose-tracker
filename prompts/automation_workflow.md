# Automation workflow — depth capture to tracked mesh

1. Capture a depth frame (RealSenseAdapter, or MockDepthCamera in simulation).
2. Back-project to a point cloud; remove the support plane; voxel-downsample.
3. User clicks seed point(s) on each object of interest.
4. `segment_from_seed` extracts each object; `MultiObjectTracker.add_object`
   registers model + descriptor + Kalman filter.
5. Per frame: cluster the cloud, `tracker.update(clusters)`, log
   `{frame, track_id, state, pose, rmse}` as JSON lines.
6. On `occluded`: keep predicting; on `reacquired`: verify descriptor
   distance before trusting the ID in downstream automation.
7. Periodically export each track's voxel model to OBJ and the trajectory
   to SVG/CSV for review.
8. Alert a human if a track stays `lost` beyond the configured frame budget
   or if RMSE exceeds the scene's tolerance — never silently invent a pose.
