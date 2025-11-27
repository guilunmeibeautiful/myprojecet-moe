#!/bin/bash
# 切到项目根目录（scripts 的上一级）
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="0,1,2,3"
torchrun --standalone --nproc_per_node=4 --master_port=29500 --module src.main --amp