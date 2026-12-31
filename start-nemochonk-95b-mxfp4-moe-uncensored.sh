#!/bin/sh
# Serves NemoChonk-Nano-95B-A7B Uncensored (MXFP4_MOE, split GGUF) on both cards at http://127.0.0.1:8081.
# For other devices on the network, give it a key of your own:
#   STRATA_API_KEY=<your key> ./start-nemochonk-95b-mxfp4-moe-uncensored.sh --host 0.0.0.0
cd "/home/john/Strata" || exit 1
MODEL_DIR="/home/john/models/nemochonk-95B-A7B"
for f in NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00002-of-00002.gguf mtp.gguf mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf; do
    if [ ! -f "$MODEL_DIR/$f" ]; then
        echo "$MODEL_DIR/$f is missing." >&2
        exit 1
    fi
done
unset LD_LIBRARY_PATH LD_PRELOAD HSA_ENABLE_INTERRUPT HSA_ENABLE_MWAITX FNX_GPU_TIMING
export STRATA_NO_PRESET=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
exec "/home/john/Strata/.venv/bin/python" "/home/john/Strata/terminal/serve/server.py" --engine strata --port 8081 --config "/home/john/Strata/configs/nemochonk-95b-rx7900xtx/strata-nemochonk-95b-mxfp4_moe-uncensored.json" "$@"
