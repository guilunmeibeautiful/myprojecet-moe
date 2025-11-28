#!/bin/bash
set -e  # 有错误就停

# ---------------- 环境变量 ----------------
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1
export PYTHONPATH=$(pwd)

# ---------------- 命令行参数 ----------------
# 第一个参数：dataset 名（和你 main 里的 --dataset 对齐）
DATASET=${1:-ETTh1}

# 要扫描的 lookback (seq_len)
LOOKBACK_LIST=(64 96 128 192 256 336 512 720)

# 要扫描的预测长度 (pred_len)
PRED_LIST=(96 192 336 720)

RESULT_DIR="results"
mkdir -p "${RESULT_DIR}"

echo "Dataset = ${DATASET}"
echo "Logs & tables will be saved to: ${RESULT_DIR}"
echo

# ---------------- 双层循环：pred_len × seq_len ----------------
for PRED_LEN in "${PRED_LIST[@]}"; do
    RESULT_FILE="${RESULT_DIR}/${DATASET}_pred${PRED_LEN}.csv"
    echo "seq_len,mse,mae" > "${RESULT_FILE}"

    echo "==============================================="
    echo "Sweep pred_len = ${PRED_LEN} -> ${RESULT_FILE}"
    echo "==============================================="

    for SEQ_LEN in "${LOOKBACK_LIST[@]}"; do
        echo "-----------------------------------------------"
        echo "Running: seq_len = ${SEQ_LEN}, pred_len = ${PRED_LEN}"
        echo "-----------------------------------------------"

        LOG_FILE="${RESULT_DIR}/log_${DATASET}_seq${SEQ_LEN}_pred${PRED_LEN}.txt"

        # ===== 这里替换成你真实用的所有参数 =====
        torchrun --nproc_per_node=2 -m src.main \
            --amp \
            --dataset "${DATASET}" \
            --seq_len "${SEQ_LEN}" \
            --pred_len "${PRED_LEN}" \
            2>&1 | tee "${LOG_FILE}"
        # ===== 上面这行里，其他超参数自己按需补全 =====

        # ---------------- 从日志中提取 MSE / MAE ----------------
        # 目标行示例： MSE: 0.29262 | MAE: 0.34212
        METRIC_LINE=$(grep "MSE:" "${LOG_FILE}" | tail -n 1)

        # 提取 MSE
        MSE=$(echo "${METRIC_LINE}" \
            | sed -E 's/.*MSE:[[:space:]]*([0-9.eE+-]+).*/\1/')

        # 提取 MAE
        MAE=$(echo "${METRIC_LINE}" \
            | sed -E 's/.*MAE:[[:space:]]*([0-9.eE+-]+).*/\1/')

        # 写入结果表：seq_len,mse,mae
        echo "${SEQ_LEN},${MSE},${MAE}" >> "${RESULT_FILE}"

        echo "Recorded: seq_len=${SEQ_LEN}, MSE=${MSE}, MAE=${MAE}"
        echo
    done
done

echo "==============================================="
echo "All sweeps finished for dataset=${DATASET}."
echo "Tables are in: ${RESULT_DIR}"
echo "==============================================="
