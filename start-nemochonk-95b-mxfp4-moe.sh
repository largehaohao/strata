#!/bin/sh
cd "/home/john/Strata" || exit 1
unset LD_LIBRARY_PATH LD_PRELOAD HSA_ENABLE_INTERRUPT HSA_ENABLE_MWAITX FNX_GPU_TIMING
export STRATA_NO_PRESET=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
exec taskset -c 0-3 "/home/john/Strata/.venv/bin/python" "/home/john/Strata/terminal/serve/server.py" --engine strata --port 8082 --config "/home/john/Strata/configs/nemochonk-95b-rx7900xtx/strata-nemochonk-95b-mxfp4_moe.json" "$@"
