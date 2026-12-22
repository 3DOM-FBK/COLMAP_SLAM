"""ATE (evo) and LaTeX report of the COLMAP-SLAM tests. Run by run_tests.py in
the colmap-slam-eval image (output folder at /out, dataset folder at /data):

    python evaluate.py /out/manifest.json <dataset index>   # ATE + figure of one dataset
    python evaluate.py /out/manifest.json report            # table + report.pdf

ATE: RMSE of the cam0 positions after an SE(3) alignment (Umeyama, no scale:
stereo is metric), in metres, as c++/test/run_machine_hall.sh. The ground
truth (body frame) is moved to cam0 by c++/test/tools/to_tum.py.
Coverage: time span of the trajectory / duration of the sequence (cam0
images). Below MIN_COVERAGE the ATE is marked in the table (tracking stopped:
it is computed on a part of the sequence only). Time, not number of poses: the
Python version writes only its keyframes.
"""
import os
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from evo.core import metrics, sync  # noqa: E402
from evo.tools import file_interface, plot  # noqa: E402

sys.path.insert(0, "/workspace/c++/test/tools")
from to_tum import cslam, euroc_gt  # noqa: E402

COLUMNS = [("python", "odometry"), ("python", "slam"), ("cpp", "odometry"), ("cpp", "slam"),
           ("ros", "odometry"), ("ros", "slam")]
LABELS = {"python": "Python", "cpp": "C++", "ros": "ROS"}
COLORS = {"python": "tab:green", "cpp": "tab:blue", "ros": "tab:red"}
STYLES = {"python": "-", "cpp": "-", "ros": "--"}  # ROS dashed: often on top of C++
MIN_COVERAGE = 0.9


def evaluate_dataset(ds):
    out = Path(ds["out"])
    gt_path = out / "groundtruth_cam0.tum"
    euroc_gt(ds["mav0"], gt_path, "cam0")
    gt = file_interface.read_tum_trajectory_file(str(gt_path))

    stamps = sorted(int(os.path.splitext(n)[0]) for n in os.listdir(os.path.join(ds["mav0"], "cam0", "data")))
    duration = (stamps[-1] - stamps[0]) * 1e-9
    ate, coverage, aligned = {}, {}, {}
    for impl, mode in COLUMNS:
        key = f"{impl}_{mode}"
        r = ds["runs"][key]
        if r["status"] != "ok":
            ate[key] = r["status"]  # n/a or fail
            continue
        try:
            tum = out / "tum" / f"{key}.tum"  # evo input (the run folders may be shared, e.g. cpp_slam/)
            tum.parent.mkdir(exist_ok=True)
            cslam(r["trajectory"], tum)
            est = file_interface.read_tum_trajectory_file(str(tum))
            coverage[key] = (est.timestamps[-1] - est.timestamps[0]) / duration
            ref, est = sync.associate_trajectories(gt, est, max_diff=0.01)
            est.align(ref, correct_scale=False)
            ape = metrics.APE(metrics.PoseRelation.translation_part)
            ape.process_data((ref, est))
            ate[key] = ape.get_statistic(metrics.StatisticsType.rmse)
            aligned[key] = est
        except Exception as e:  # e.g. empty trajectory
            print(f"{ds['name']} {key}: {e}")
            ate[key] = "fail"

    # Top view of the aligned trajectories: odometry | SLAM
    fig = plt.figure(figsize=(11, 5))
    for i, mode in enumerate(("odometry", "slam")):
        ax = plot.prepare_axis(fig, plot.PlotMode.xy, 121 + i)
        plot.traj(ax, plot.PlotMode.xy, gt, style="--", color="gray", label="ground truth")
        for impl in ("python", "cpp", "ros"):
            key = f"{impl}_{mode}"
            if key in aligned:
                partial = "" if coverage[key] >= MIN_COVERAGE else f", {coverage[key]:.0%} of the sequence"
                plot.traj(ax, plot.PlotMode.xy, aligned[key], style=STYLES[impl], color=COLORS[impl],
                          label=f"{LABELS[impl]} ({ate[key]:.2f} m{partial})", alpha=0.8)
        ax.set_title("Odometry" if mode == "odometry" else "SLAM (odometry + loop closure + pose graph)",
                     fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "trajectories.pdf")
    with open(out / "ate.json", "w") as f:
        json.dump({"ate": ate, "coverage": coverage}, f, indent=2)
    print(ds["name"], ate, coverage)


def tex(s):
    return str(s).replace("_", r"\_")


def fmt(value, best, coverage):
    if isinstance(value, str):
        return {"n/a": "--", "fail": "fail"}.get(value, value)
    s = f"{value:.3f}"
    if value == best:
        s = rf"\textbf{{{s}}}"
    return s + (r"$^\dagger$" if coverage < MIN_COVERAGE else "")


def report(manifest):
    out = Path("/out")
    rows, text = [], []
    header = "dataset".ljust(16) + "features".ljust(12) + "".join(f"{LABELS[i]} {m[:4]}".rjust(13) for i, m in COLUMNS)
    text.append(header)
    for ds in manifest["datasets"]:
        with open(Path(ds["out"]) / "ate.json") as f:
            result = json.load(f)
        keys = [f"{i}_{m}" for i, m in COLUMNS]
        values = [result["ate"][k] for k in keys]
        cov = [result["coverage"].get(k, 1.0) for k in keys]
        # Best value among the trajectories that cover the sequence
        numbers = [v for v, c in zip(values, cov) if not isinstance(v, str) and c >= MIN_COVERAGE]
        best = min(numbers) if numbers else None
        rows.append(tex(ds["dataset"]) + " & " + tex(ds["feature"]) + " & " + " & ".join(fmt(v, best, c) for v, c in zip(values, cov))
                    + r" \\")
        text.append(ds["dataset"].ljust(16) + ds["feature"].ljust(12) + "".join(
            (v if isinstance(v, str) else f"{v:.3f}" + ("*" if c < MIN_COVERAGE else "")).rjust(13)
            for v, c in zip(values, cov)))
    (out / "ate_table.txt").write_text("ATE RMSE [m]\n" + "\n".join(text) + "\n"
                                      + f"* = trajectory covering < {MIN_COVERAGE:.0%} of the sequence\n")

    s = manifest["settings"]
    settings = (f"Local features: {tex(', '.join(s['features']))}, {s['num_features']} per image"
                + " (superpoint: MagicLeap weights in Python, open weights in C++ and ROS)"
                * ("superpoint" in s["features"])
                + f". Python: minimal solver {'on' if s['python']['min_solver'] else 'off'}."
                + f" C++ and ROS: PnP {tex(s['cpp_ros']['pnp'])}, ROS bag rate {s['cpp_ros']['ros_rate']}.")
    figures = "\n".join(
        rf"""\begin{{figure}}[H]\centering
\includegraphics[width=\textwidth]{{{ds['name']}/trajectories.pdf}}
\caption{{{tex(ds['dataset'])}, {tex(ds['feature'])}: aligned trajectories, top view (x-y, metres).}}
\end{{figure}}""" for ds in manifest["datasets"])
    doc = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{float}}
\begin{{document}}
\section*{{COLMAP-SLAM tests}}
{manifest['date']}. {settings}

\begin{{table}}[H]\centering
\begin{{tabular}}{{ll cc cc cc}}
\toprule
 & & \multicolumn{{2}}{{c}}{{Python}} & \multicolumn{{2}}{{c}}{{C++}} & \multicolumn{{2}}{{c}}{{ROS}} \\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
Dataset & Features & Odometry & SLAM & Odometry & SLAM & Odometry & SLAM \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\caption{{ATE RMSE [m] of cam0, SE(3) alignment to the ground truth (no scale). Best per row in bold.
-- = not run or not available (the Python version has no loop closure), fail = the run failed (see its log.txt),
$^\dagger$ = the trajectory covers less than {MIN_COVERAGE * 100:.0f}\% of the sequence (tracking lost): ATE of that part only.
Python: keyframes only (its trajectory output); C++ and ROS: every frame.}}
\end{{table}}

{figures}
\end{{document}}
"""
    (out / "report.tex").write_text(doc)
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                            cwd=out, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        sys.exit("pdflatex failed")
    for ext in ("aux", "log"):
        (out / f"report.{ext}").unlink(missing_ok=True)
    print("report.pdf written")


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        manifest = json.load(f)
    if sys.argv[2] == "report":
        report(manifest)
    else:
        evaluate_dataset(manifest["datasets"][int(sys.argv[2])])
