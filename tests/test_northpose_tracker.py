# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Abu Samet Ibna Haque
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest, tempfile, io
from contextlib import redirect_stdout
from northpose_tracker.core import *
from northpose_tracker.cli import main

def _run_main(args, buf):
    with redirect_stdout(buf):
        return main(args)
MODEL = synthetic_object("lshape")

class TestNorthPose(unittest.TestCase):
    def test_centroid(self):
        assert centroid([(0,0,0),(2,0,0)]) == (1,0,0)
    def test_centroid_empty(self):
        with self.assertRaises(ValueError): centroid([])
    def test_bbox(self):
        assert bbox_size([(0,0,0),(1,2,3)]) == (1,2,3)
    def test_downsample_reduces(self):
        pts=[(i*0.01,0,0) for i in range(20)]; assert len(downsample(pts,0.05))<20
    def test_downsample_bad(self):
        with self.assertRaises(ValueError): downsample([(0,0,0)],0)
    def test_outlier_removal(self):
        pts=[(i*0.01,0,0) for i in range(10)]+[(10,10,10)]
        assert (10,10,10) not in remove_outliers(pts)
    def test_rotation_x_90(self):
        p=mat_vec(rotation_x(90),(0,1,0)); assert abs(p[2]-1)<1e-9
    def test_rotation_z_90(self):
        p=mat_vec(rotation_z(90),(1,0,0)); assert abs(p[1]-1)<1e-9
    def test_euler_is_rotation(self):
        assert is_rotation(rotation_euler(10,20,30))
    def test_axis_angle_is_rotation(self):
        assert is_rotation(rotation_axis_angle((1,1,0),45))
    def test_axis_angle_zero(self):
        with self.assertRaises(ValueError): rotation_axis_angle((0,0,0),10)
    def test_rotation_angle(self):
        assert abs(rotation_angle_deg(rotation_z(30))-30)<1e-6
    def test_kabsch_exact(self):
        r,t=rotation_euler(10,20,30),(0.5,-0.2,0.8)
        R,T,rmse=kabsch(MODEL,transform_points(MODEL,r,t))
        assert rmse<1e-9 and evaluate_pose(Pose(R,T),Pose(r,t))["rotation_error_deg"]<1e-4
    def test_kabsch_needs_pairs(self):
        with self.assertRaises(ValueError): kabsch([(0,0,0)],[(0,0,0)])
    def test_kabsch_identity(self):
        R,T,rmse=kabsch(MODEL,MODEL); assert rmse<1e-9 and vdist(T,(0,0,0))<1e-9
    def test_pose_compose_inverse(self):
        p=Pose(rotation_euler(5,5,5),(1,2,3))
        q=p.compose(p.inverse()); assert vdist(q.translation,(0,0,0))<1e-9
    def test_pose_dict(self):
        assert Pose().to_dict()["translation"]==[0,0,0]
    def test_icp_small_rotation(self):
        truth=Pose(rotation_euler(5,-8,12),(0.3,0.1,0.8))
        est=icp(MODEL,truth.apply(MODEL))
        err=evaluate_pose(est,truth); assert err["translation_error_m"]<0.01 and err["rotation_error_deg"]<2
    def test_icp_translation_only(self):
        est=icp(MODEL,transform_points(MODEL,IDENTITY,(0.2,0,0)))
        assert vdist(est.translation,(0.2,0,0))<0.01
    def test_icp_needs_points(self):
        with self.assertRaises(ValueError): icp([(0,0,0)],MODEL)
    def test_parse_xyz(self):
        assert parse_xyz("1 2 3\n4,5,6\n")==[(1,2,3),(4,5,6)]
    def test_parse_xyz_comment(self):
        assert parse_xyz("# hi\n1 2 3")==[(1,2,3)]
    def test_parse_csv_header(self):
        assert parse_csv_points("x,y,z\n1,2,3")==[(1,2,3)]
    def test_parse_csv_no_header(self):
        assert parse_csv_points("1,2,3")==[(1,2,3)]
    def test_parse_json_list(self):
        assert parse_json_points("[[1,2,3]]")==[(1,2,3)]
    def test_parse_json_dicts(self):
        assert parse_json_points('{"points":[{"x":1,"y":2,"z":3}]}')==[(1,2,3)]
    def test_dump_xyz_roundtrip(self):
        assert parse_xyz(dump_xyz([(1,2,3)]))==[(1,2,3)]
    def test_segment_click(self):
        frame=transform_points(MODEL,IDENTITY,(0,0,0.8))+[(2,2,2),(2.01,2,2)]
        seg=segment_from_seed(frame,(0,0,0.8),0.08); assert len(seg)>=len(MODEL)*0.8
    def test_segment_excludes_far(self):
        seg=segment_from_seed([(0,0,0),(0.01,0,0),(5,5,5)],(0,0,0),0.05); assert len(seg)==2
    def test_segment_bad_radius(self):
        with self.assertRaises(ValueError): segment_from_seed(MODEL,(0,0,0),0)
    def test_segment_multi_seed(self):
        pts=[(0,0,0),(0.01,0,0),(1,0,0),(1.01,0,0)]
        assert len(segment_from_seeds(pts,[(0,0,0),(1,0,0)],0.05))==4
    def test_cluster_two_objects(self):
        a=transform_points(MODEL,IDENTITY,(-0.5,0,0.8)); b=transform_points(MODEL,IDENTITY,(0.5,0,0.8))
        assert len(cluster_points(a+b,0.08))==2
    def test_remove_plane(self):
        pts=[(0,0,0),(0.1,0,0),(0,0,0.5)]; assert remove_plane(pts)==[(0,0,0.5)]
    def test_descriptor_invariant(self):
        moved=transform_points(MODEL,rotation_euler(0,0,40),(1,2,3))
        assert descriptor_distance(shape_descriptor(MODEL),shape_descriptor(moved))<0.15
    def test_descriptor_differs_by_shape(self):
        assert descriptor_distance(shape_descriptor(MODEL),
            shape_descriptor(synthetic_object("cylinder")))>0.05
    def test_descriptor_similarity_range(self):
        s=descriptor_similarity(shape_descriptor(MODEL),shape_descriptor(MODEL)); assert s==1.0
    def test_kalman_predict_moves(self):
        kf=KalmanFilter((0,0,0)); kf.x[3]=1.0; assert kf.predict(1.0)[0]==1.0
    def test_kalman_update_pulls(self):
        kf=KalmanFilter((0,0,0)); kf.predict(); p=kf.update((1,0,0)); assert 0<p[0]<=1
    def test_kalman_tracks_velocity(self):
        kf=KalmanFilter((0,0,0))
        for i in range(1,8): kf.predict(); kf.update((float(i),0,0))
        assert kf.velocity[0]>0.5
    def test_voxel_add_and_len(self):
        vm=VoxelModel(0.1); vm.add_points([(0,0,0),(0.01,0,0),(1,0,0)]); assert len(vm)==2
    def test_voxel_obj(self):
        vm=VoxelModel(0.1); vm.add_points([(0,0,0)]); obj=vm.to_obj()
        assert obj.count("\nv ")==8 and "\nf " in obj
    def test_voxel_bad(self):
        with self.assertRaises(ValueError): VoxelModel(0)
    def test_tracker_add_and_update(self):
        tr=MultiObjectTracker(); tr.add_object(transform_points(MODEL,IDENTITY,(0,0,0.8)))
        out=tr.update([transform_points(MODEL,IDENTITY,(0.03,0,0.8))])
        assert list(out.values())==["tracking"]
    def test_tracker_occlusion_then_reacquire(self):
        seq,_=simulate_sequence(12); tr=MultiObjectTracker()
        tr.add_from_click(seq[0],centroid(seq[0]),0.08)
        states=[list(tr.update([f] if f else []).values())[0] for f in seq[1:]]
        assert "occluded" in states and "reacquired" in states
    def test_tracker_multi_object(self):
        a=transform_points(MODEL,IDENTITY,(-0.4,0,0.8))
        b=transform_points(synthetic_object("cylinder"),IDENTITY,(0.4,0,0.8))
        tr=MultiObjectTracker(); tr.add_object(a); tr.add_object(b)
        out=tr.update([transform_points(MODEL,IDENTITY,(-0.37,0,0.8)),
                       transform_points(synthetic_object("cylinder"),IDENTITY,(0.43,0,0.8))])
        assert len(out)==2 and set(out.values())=={"tracking"}
    def test_tracker_lost_after_max_missed(self):
        tr=MultiObjectTracker(max_missed=2); tr.add_object(transform_points(MODEL,IDENTITY,(0,0,0.8)))
        for _ in range(3): out=tr.update([])
        assert list(out.values())==["lost"]
    def test_tracker_new_object_discovered(self):
        tr=MultiObjectTracker(); tr.add_object(transform_points(MODEL,IDENTITY,(-0.4,0,0.8)))
        tr.update([transform_points(MODEL,IDENTITY,(-0.4,0,0.8)),
                   transform_points(synthetic_object("cylinder"),IDENTITY,(0.6,0,0.8))])
        assert len(tr.tracks)==2
    def test_tracker_summary(self):
        tr=MultiObjectTracker(); tr.add_object(MODEL)
        s=tr.summary(); assert s[0]["id"]==1 and s[0]["voxels"]>0
    def test_tracker_trajectory_grows(self):
        seq,_=simulate_sequence(6,occluded=()); tr=MultiObjectTracker()
        tr.add_from_click(seq[0],centroid(seq[0]),0.08)
        for f in seq[1:]: tr.update([f])
        assert len(next(iter(tr.tracks.values())).trajectory)==6
    def test_depth_backprojection(self):
        pts=depth_image_to_points([[1.0,0.0]],[100,100][0],100,0,0)
        assert pts==[(0,0,1.0)]
    def test_mock_camera(self):
        cam=MockDepthCamera(); f=cam.capture([MODEL]); assert len(f.points)==len(MODEL) and f.source=="mock"
    def test_mock_camera_noise(self):
        cam=MockDepthCamera(3); f=cam.capture([MODEL],noise=0.001); assert f.points!=MODEL
    def test_realsense_adapter_interface(self):
        a=RealSenseAdapter(); assert isinstance(a.available(),bool)
        if not a.available():
            with self.assertRaises(RuntimeError): a.capture()
    def test_synthetic_kinds(self):
        for k in ("box","lshape","cylinder"): assert len(synthetic_object(k))>10
    def test_synthetic_bad(self):
        with self.assertRaises(ValueError): synthetic_object("nope")
    def test_simulate_occlusion_frames(self):
        seq,truth=simulate_sequence(8,occluded=(3,4))
        assert seq[3]==[] and seq[4]==[] and len(truth)==8
    def test_run_demo(self):
        r=run_demo(); assert r["error"]["translation_error_m"]<0.02 and "reacquired" in r["states"]
    def test_evaluate_pose_zero(self):
        assert evaluate_pose(Pose(),Pose())["rotation_error_deg"]==0
    def test_evaluate_trajectory(self):
        r=evaluate_trajectory([(0,0,0),(1,0,0)],[(0,0,0),(1,0,0)]); assert r["rmse_m"]==0
    def test_occlude_keeps_slice(self):
        assert len(occlude(MODEL,0.5))<len(MODEL)
    def test_add_noise_deterministic(self):
        assert add_noise(MODEL,0.01,5)==add_noise(MODEL,0.01,5)
    def test_render_svg(self):
        svg=render_svg(MODEL,[(0,0,0),(0.1,0.1,0)])
        assert svg.startswith("<svg") and "#0A1F44" in svg and "#C9A227" in svg
    def test_cli_demo(self):
        _buf=io.StringIO()
        assert _run_main(["demo","--frames","8"],_buf)==0
        assert json.loads(_buf.getvalue())["frames"]==8
    def test_cli_evaluate(self):
        _buf=io.StringIO()
        assert _run_main(["evaluate"],_buf)==0
        assert "rotation_error_deg" in json.loads(_buf.getvalue())
    def test_cli_segment(self):
        tmp_path=Path(tempfile.mkdtemp())
        _buf=io.StringIO()
        p=tmp_path/"cloud.xyz"; p.write_text(dump_xyz(transform_points(MODEL,IDENTITY,(0,0,0.8))))
        assert _run_main(["segment",str(p),"--seed","0","0","0.8","--radius","0.08"],_buf)==0
        assert json.loads(_buf.getvalue())["segment_points"]>10
    def test_cli_mesh(self):
        tmp_path=Path(tempfile.mkdtemp())
        _buf=io.StringIO()
        p=tmp_path/"cloud.xyz"; p.write_text(dump_xyz(MODEL)); out=tmp_path/"m.obj"
        assert _run_main(["mesh",str(p),"--out",str(out)],_buf)==0 and out.exists()

if __name__=='__main__': unittest.main()
