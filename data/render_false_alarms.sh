#!/bin/sh
# Healthy episodes 7-9 with one nuisance change each, for the RQ2 false-alarm tests.
set -e
R="python -u data/render_demos.py --episodes 7-9"
$R --light_scale 0.6         --out data/traj/demo_eval_fa_light_dim
$R --light_scale 1.4         --out data/traj/demo_eval_fa_light_bright
$R --light_scale 0.35        --out data/traj/demo_eval_fa_light_vdim
$R --light_tint 1.0,0.8,0.6  --out data/traj/demo_eval_fa_light_warm
$R --distractor              --out data/traj/demo_eval_fa_distractor
$R --cam_daz 0.5             --out data/traj/demo_eval_fa_cam_rot05
$R --cam_daz 1.0             --out data/traj/demo_eval_fa_cam_rot10
$R --cam_shift 0,0.005,0     --out data/traj/demo_eval_fa_cam_shift5mm
echo ALL DONE
