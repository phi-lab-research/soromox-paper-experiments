#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export DO_NOT_TRACK=1 HYPERFRAMES_NO_TELEMETRY=1
if [[ -n "${CHROME:-}" ]]; then
  export HYPERFRAMES_BROWSER_PATH="$CHROME"
elif [[ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]]; then
  export HYPERFRAMES_BROWSER_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
fi
mkdir -p outputs
scenes=$(node --input-type=module -e "import {timeline} from './src/timeline.js';console.log(timeline.map(s=>s.name).join(' '))")
if [[ $# -eq 0 ]]; then set -- $scenes join; fi
for part in "$@"; do
  if [[ "$part" == join ]]; then
    for s in $scenes; do echo "file '$s.mp4'"; done > outputs/concat.txt
    ffmpeg -loglevel error -y -f concat -safe 0 -i outputs/concat.txt -an -c copy -movflags +faststart outputs/SoRoMoX.mp4
    cp outputs/SoRoMoX.mp4 SoRoMoX.mp4
    node scripts/build_storyboard_player.mjs
  elif [[ "$part" == credits && -f outputs/title.mp4 ]]; then
    cp outputs/title.mp4 outputs/credits.mp4
  else
    node scripts/build_hyperframes_project.mjs "$part"
    node_modules/.bin/hyperframes render "build/$part" --strict --fps 30 --workers "${WORKERS:-2}" --crf 16 --output "$PWD/outputs/$part.mp4"
  fi
done
