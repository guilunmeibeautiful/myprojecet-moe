#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1
export PYTHONPATH=$(pwd)

torchrun --nproc_per_node=2 --master_port=29502 -m src.main --amp --rbf_debug
