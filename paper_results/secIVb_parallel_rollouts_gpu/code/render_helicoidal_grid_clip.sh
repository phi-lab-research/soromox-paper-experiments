#!/usr/bin/env bash
# Run on a CUDA host after simulate_helicoidal_robot.py has exported helix.npz.
set -euo pipefail
cd "$(dirname "$0")/../../.."
section=paper_results/secIVb_parallel_rollouts_gpu
mkdir -p "$section/data/video"
python "$section/code/render_helicoidal_grid_frames.py" video/build/helix.npz video/build/grid-rtx --samples 64
uv run python "$section/code/composite_helicoidal_grid_shadows.py" video/build/grid-rtx video/build/grid
ffmpeg -y -framerate 24 -i video/build/grid/%04d.png -frames:v 336 -c:v libx264 -preset fast \
  -crf 15 -pix_fmt yuv420p -movflags +faststart video/build/helicoidal_grid.mp4
mv video/build/helicoidal_grid.mp4 "$section/data/video/helicoidal_grid.mp4"
