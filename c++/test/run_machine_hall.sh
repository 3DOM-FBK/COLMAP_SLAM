#!/usr/bin/env bash
# Stereo COLMAP-SLAM on a EuRoC Machine Hall sequence, ATE with evo, report.
#
#   test/run_machine_hall.sh [SEQUENCE] [extra colmap_slam options]
#   e.g. test/run_machine_hall.sh MH_01_easy
#        RESULTS_NAME=MH_01_easy_sift test/run_machine_hall.sh MH_01_easy --detector sift
#
# RESULTS_NAME (default: SEQUENCE) is the results folder. The report
# (test/report.tex, which reads results/MH_01_easy) is compiled only for the
# default name, so variants do not overwrite it.
#
# Run from c++/ (or anywhere: paths are resolved from this script). Needs the
# images colmap-slam-cpp (../Dockerfile, build/ already compiled) and
# colmap-slam-eval (test/Dockerfile.eval, built here if missing).
#
# Output in test/results/<SEQUENCE>/:
#   slam/                   colmap_slam outputs (trajectory.txt, loops.txt, ...)
#   colmap_slam.log         console output of the run
#   *.tum                   ground truth (cam0) and estimates in TUM format
#   ate_*.zip, ate_*.pdf    evo results and plots (SE(3) alignment, no scale)
#   trajectories.pdf        top view of all trajectories
#   ate_table.tex, run_table.tex, summary.txt
# then test/report.pdf is compiled from test/report.tex.
set -euo pipefail

SEQ="${1:-MH_01_easy}"
shift || true
TEST_DIR="$(cd "$(dirname "$0")" && pwd)"
CPP_DIR="$(dirname "$TEST_DIR")"
REPO_DIR="$(dirname "$CPP_DIR")"

MAV0="../assets/machine_hall/${SEQ}/${SEQ}/mav0"  # relative to c++/
RESULTS_NAME="${RESULTS_NAME:-${SEQ}}"
OUT="test/results/${RESULTS_NAME}"
[ -d "${CPP_DIR}/${MAV0}" ] || { echo "Dataset not found: ${CPP_DIR}/${MAV0}"; exit 1; }
rm -rf "${CPP_DIR:?}/${OUT}"
mkdir -p "${CPP_DIR}/${OUT}"

echo "== 1/3 colmap_slam (stereo) on ${SEQ}"
"${CPP_DIR}/run_docker.sh" ./build/colmap_slam "${MAV0}" \
    calibration/calibration_euroc.yaml calibration/camera_rig_euroc.yaml \
    --pnp poselib --report -o "${OUT}/slam" "$@" 2>&1 | grep -v '^[0-9]*\.png:' \
    | tee "${CPP_DIR}/${OUT}/colmap_slam.log"

echo "== 2/3 evo: ATE"
docker image inspect colmap-slam-eval > /dev/null 2>&1 ||
    docker build -t colmap-slam-eval -f "${TEST_DIR}/Dockerfile.eval" "${TEST_DIR}"
EVAL=(docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "${REPO_DIR}:/workspace"
      -w /workspace/c++ colmap-slam-eval)
"${EVAL[@]}" bash -c "
set -e
cd ${OUT}
python ../../tools/to_tum.py euroc-gt ../../../${MAV0} groundtruth_cam0.tum
python ../../tools/to_tum.py cslam slam/trajectory.txt odometry.tum
python ../../tools/to_tum.py cslam slam/trajectory_optimized.txt optimized.tum
for est in odometry optimized; do
    # SE(3) Umeyama alignment (stereo: metric, no scale correction).
    evo_ape tum groundtruth_cam0.tum \${est}.tum --align --pose_relation trans_part \
        --plot_mode xy --save_results ate_\${est}.zip --save_plot ate_\${est}.pdf --no_warnings
done
evo_traj tum odometry.tum optimized.tum --ref groundtruth_cam0.tum --align \
    --plot_mode xy --save_plot trajectories.pdf --no_warnings
python ../../tools/make_tables.py .
"

echo "== 3/3 report"
if [ "${RESULTS_NAME}" != "${SEQ}" ]; then
    echo "results in ${OUT} (report not compiled: it reads results/${SEQ})"
    exit 0
fi
"${EVAL[@]}" bash -c "cd test && pdflatex -interaction=nonstopmode -halt-on-error report.tex > /dev/null \
    && pdflatex -interaction=nonstopmode -halt-on-error report.tex > /dev/null \
    && rm -f report.aux report.log report.out && echo 'test/report.pdf written'"
