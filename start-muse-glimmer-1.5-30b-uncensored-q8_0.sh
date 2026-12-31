#!/bin/sh
cd "/home/john/Strata" || exit 1
unset LD_LIBRARY_PATH LD_PRELOAD HSA_ENABLE_INTERRUPT HSA_ENABLE_MWAITX FNX_GPU_TIMING
export STRATA_NO_PRESET=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
exec taskset -c 0-3 "/home/john/Strata/.venv/bin/python" "/home/john/Strata/terminal/serve/server.py" --engine strata --port 8081 --config "/home/john/Strata/configs/muse-glimmer-1.5-30b-rx7900xtx/strata-muse-glimmer-1.5-30b-uncensored-q8_0.json" "$@"
