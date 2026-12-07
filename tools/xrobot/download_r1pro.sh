#!/bin/bash
# Galaxea R1 Pro model files (USD + URDF + cuRobo configs, MIT) from the BEHAVIOR-1K robot assets on Hugging Face.
# Model files only, nothing from them is executed. usage: download_r1pro.sh [dest]  (default /data/yelin/robot_models/r1pro)
# -> <dest>/hf/models/r1pro/{usd,urdf,curobo,misc}; XROBOT_MODELS=<dest>/hf/models. mm-dev4 copy: sim/tmp/robot_models/r1pro
set -eu
D=${1:-/data/yelin/robot_models/r1pro}
mkdir -p "$D"
python3 -c "
from huggingface_hub import snapshot_download
print(snapshot_download(\"behavior-1k/omnigibson-robot-assets\", repo_type=\"dataset\",
                        allow_patterns=[\"models/r1pro/*\", \"models/r1pro/**\", \"LICENSE*\", \"README*\"], local_dir=\"$D/hf\"))"
du -sh "$D/hf/models/r1pro"
