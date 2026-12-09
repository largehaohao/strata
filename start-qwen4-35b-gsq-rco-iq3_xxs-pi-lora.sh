#!/bin/sh
# Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS + Pi LoRA Adapter + standalone MTP draft (split engine, 2x RX 7900 XTX)
# Config: configs/qwen4-35b-rx7900xtx/strata-qwen4-35b-gsq-rco-iq3_xxs-pi-lora.json
cd "/home/john/Strata" || exit 1
unset LD_LIBRARY_PATH LD_PRELOAD HSA_ENABLE_INTERRUPT HSA_ENABLE_MWAITX FNX_GPU_TIMING
export STRATA_NO_PRESET=1 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0

MODEL_DIR="/home/data/Strata-data/models/qwen4-35b-a3b"
SHARD1="$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
SHARD2="$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
# Shard 2 holds only per_layer_token_embd.weight (the PLE table). The native GSQ shard 2 is not
# downloaded; the UD-Q6_K_XL shard 2 carries the same tensor (same shape) and is what the existing
# GSQ q4_lite launch uses as --ple-gguf. Link it under the GSQ shard-2 name the loader expects.
PLE_SRC="$MODEL_DIR/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
if [ ! -e "$SHARD2" ]; then
    if [ -e "$PLE_SRC" ]; then
        ln -s "$PLE_SRC" "$SHARD2" || exit 1
    else
        echo "missing shard 2 and PLE source: $SHARD2 / $PLE_SRC" >&2
        exit 1
    fi
fi
for f in "$SHARD1" \
         "/home/data/models/Qwen4-35B-A3B-pi-adapted-xhigh-preview/adapter_model.safetensors" \
         "/home/data/models/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"; do
    if [ ! -e "$f" ]; then
        echo "missing required file: $f" >&2
        exit 1
    fi
done

exec taskset -c 0-3 "/home/john/Strata/.venv/bin/python" "/home/john/Strata/terminal/serve/server.py" --engine strata --port 8081 --config "/home/john/Strata/configs/qwen4-35b-rx7900xtx/strata-qwen4-35b-gsq-rco-iq3_xxs-pi-lora.json" "$@"
