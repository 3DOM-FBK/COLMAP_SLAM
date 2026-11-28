"""LaTeX tables from evo result files (evo_ape --save_results) and the run log.

  python make_tables.py <results_dir>

Reads <results_dir>/ate_*.zip (evo results) and <results_dir>/colmap_slam.log,
writes <results_dir>/ate_table.tex, run_table.tex and summary.txt. The
statistics are the ones evo computed; nothing is recomputed here.
"""
import glob
import os
import re
import sys

from evo.tools import file_interface

LABELS = {
    "ate_odometry": "Odometry (colmap-odometry)",
    "ate_optimized": "Pose graph (odometry + loops)",
}

d = sys.argv[1]
rows, summary = [], []
for name in ["ate_odometry", "ate_optimized"]:
    path = os.path.join(d, name + ".zip")
    if not os.path.exists(path):
        continue
    res = file_interface.load_res_file(path)
    s = res.stats
    n = len(res.np_arrays["error_array"])
    rows.append(f"{LABELS[name]} & {n} & {s['rmse']:.3f} & {s['mean']:.3f} & {s['median']:.3f} & "
                f"{s['std']:.3f} & {s['min']:.3f} & {s['max']:.3f} \\\\")
    summary.append(f"{name}: poses {n}, rmse {s['rmse']:.4f}, mean {s['mean']:.4f}, "
                   f"median {s['median']:.4f}, std {s['std']:.4f}, min {s['min']:.4f}, max {s['max']:.4f}")

with open(os.path.join(d, "ate_table.tex"), "w") as f:
    f.write("\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
            "Trajectory & Poses & RMSE & Mean & Median & Std & Min & Max \\\\\n\\midrule\n")
    f.write("\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# Run statistics printed by colmap_slam.
log = open(os.path.join(d, "colmap_slam.log")).read()


def find(pattern, default="--"):
    m = re.search(pattern, log, re.M)
    return m.group(1) if m else default


def find2(pattern):
    m = re.search(pattern, log, re.M)
    return f"{m.group(1)} / {m.group(2)}" if m else "--"


run = [
    ("Images", find(r"^Images: (\d+)")),
    ("Keyframes", find(r"\): (\d+) keyframes")),
    ("Loop candidates, verified", str(len(re.findall(r"^Verified loop", log, re.M)))),
    ("Loop candidates, not verified", str(len(re.findall(r"^Tentative loop", log, re.M)))),
    ("Loop edges in the pose graph", find(r"^pose graph: .*?(\d+) loop edges")),
    ("NetVLAD device", find(r"NetVLAD on (\w+)")),
    ("Odometry per frame, ms (mean)", find(r"^frame total\s+\d+\s+([\d.]+)")),
    ("NetVLAD + search per keyframe, ms", find(r"keyframes, ([\d.]+) ms per keyframe")),
    ("Loop-check delay, ms (mean / max)", find2(r"delay after publication: mean ([\d.]+) ms, max ([\d.]+) ms")),
    ("Pose-graph update, ms (mean / max)", find2(r"^pose graph: .*?updates, ([\d.]+) ms mean, ([\d.]+) ms max")),
]
with open(os.path.join(d, "run_table.tex"), "w") as f:
    f.write("\\begin{tabular}{lr}\n\\toprule\n")
    for k, v in run:
        f.write(f"{k} & {v.replace('_', ' ')} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
summary += [f"{k}: {v}" for k, v in run]
open(os.path.join(d, "summary.txt"), "w").write("\n".join(summary) + "\n")
print("\n".join(summary))
