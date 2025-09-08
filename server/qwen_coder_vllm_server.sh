#!/bin/bash
# USAGE: bash qwen_coder_vllm_server.sh
# HELP: vllm serve --help

source $(conda info --base)/etc/profile.d/conda.sh
conda activate vllm_env

qwen_model_path="../model/Qwen3-Coder-30B-A3B-Instruct/"
CUDA_VISIBLE_DEVICES=0 vllm serve $qwen_model_path \
    --served-model-name Qwen/Qwen3-Coder-30B-A3B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key token-kcgyrk \
    --gpu-memory-utilization 0.8 \
    --max-model-len 8192 \
    --tensor-parallel-size 1 \
    --enable-prefix-caching \
    --max-num-batched-tokens 51200
