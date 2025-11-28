# analysis/rbf_gate_analysis.py
import torch
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")  # 在无显示环境下画图
import matplotlib.pyplot as plt

from torch.utils.tensorboard import SummaryWriter
from src.own import MoE  # 你 MoE / Gate 所在模块


def _get_target_layer_ids(total_num_layers: int) -> List[int]:
    """
    返回需要监控的 MoE 层下标（0-based）：
      - 2/3 深度那一层
      - 最后一层
    """
    if total_num_layers <= 0:
        return []

    last_id = total_num_layers - 1
    if total_num_layers < 3:
        return [last_id]

    two_third = int(total_num_layers * 2.0 / 3.0) - 1  # 0-based
    two_third = max(0, min(two_third, last_id))

    if two_third == last_id:
        return [last_id]
    else:
        return [two_third, last_id]


def _pca_2d(tokens: torch.Tensor, centers: torch.Tensor):
    """
    tokens: (N_s, d)
    centers: (K, d)
    返回 tokens_2d, centers_2d 形状 (N_s, 2), (K, 2)
    """
    device = tokens.device
    all_points = torch.cat([tokens, centers], dim=0)  # (N_s + K, d)
    # 去均值
    mean = all_points.mean(dim=0, keepdim=True)
    X = all_points - mean
    # SVD -> 主成分
    # (U, S, Vh) 中 Vh: (d, d), 取前两行当 PCs
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    components = Vh[:2].T  # (d, 2)
    projected = X @ components  # (N_s + K, 2)

    N = tokens.size(0)
    tokens_2d = projected[:N]
    centers_2d = projected[N:]
    return tokens_2d, centers_2d


def log_rbf_gate_stats_for_model(
    writer: SummaryWriter,
    model: torch.nn.Module,
    epoch: int,
    total_num_layers: int,
    save_root: Path = Path("analysis") / "rbf_pca"
):
    """
    对 model 中的 MoE.gate 做 RBF 相关统计，并写入 TensorBoard：
      1. RBF 输出均值 (直方图)
      2. 线性层输出 logits 均值 (直方图)
      3. 线性层权重对每个 RBF 质心的 L2 强度 (直方图)
      4. token vs 质心在 PCA-2D 上的散点图
      5. 质心 & sigma 更新量 (直方图)

    只处理:
      - 2/3 深度那一层
      - 最后一层
    """
    save_root.mkdir(parents=True, exist_ok=True)

    target_layer_ids = set(_get_target_layer_ids(total_num_layers))
    if not target_layer_ids:
        return

    layer_id = 0
    for m in model.modules():
        if not isinstance(m, MoE):
            continue

        if layer_id not in target_layer_ids:
            layer_id += 1
            continue

        gate = m.gate
        # 必须开启 rbf_debug 且已经缓存过一次
        if not getattr(gate, "rbf_debug", False):
            layer_id += 1
            continue

        x_sample = gate.last_x_sample     # (N_s, d)
        rbf_sample = getattr(gate, "last_rbf_out_sample", None)   # (N_s, K)
        logits_sample = getattr(gate, "last_logits_sample", None) # (N_s, E)
        centers = gate.last_centers       # (K, d)
        sigmas = gate.last_sigmas         # (K,)

        if x_sample is None or rbf_sample is None or logits_sample is None:
            layer_id += 1
            continue
        if centers is None or sigmas is None:
            layer_id += 1
            continue

        # 保证是 2D tensor
        x_sample = x_sample.view(x_sample.size(0), -1)
        rbf_sample = rbf_sample.view(rbf_sample.size(0), -1)
        logits_sample = logits_sample.view(logits_sample.size(0), -1)
        centers = centers.view(centers.size(0), -1)
        sigmas = sigmas.view(-1)

        num_rbf = rbf_sample.size(1)

        # ---------- 1) RBF 输出均值直方图 ----------
        rbf_mean = rbf_sample.mean(dim=0)  # (K,)
        writer.add_histogram(
            tag=f"rbf/layer_{layer_id}/rbf_out_mean",
            values=rbf_mean,
            global_step=epoch
        )

        # ---------- 2) 线性层输出 logits 均值直方图 ----------
        logits_mean = logits_sample.mean(dim=0)  # (E,)
        writer.add_histogram(
            tag=f"rbf/layer_{layer_id}/logits_mean",
            values=logits_mean,
            global_step=epoch
        )

        # ---------- 3) 线性层权重：每个 RBF 质心的 L2 强度 ----------
        # linear.weight: (num_experts, num_rbf_neurons)
        W = gate.linear.weight.detach().cpu()  # (E, K)
        weight_l2_per_rbf = torch.norm(W, p=2, dim=0)  # (K,)
        writer.add_histogram(
            tag=f"rbf/layer_{layer_id}/linear_weight_l2",
            values=weight_l2_per_rbf,
            global_step=epoch
        )

        # ---------- 4) PCA: token vs 质心 分布 ----------
        try:
            if x_sample.size(0) >= 2:
                tokens_2d, centers_2d = _pca_2d(x_sample, centers)  # (N_s,2), (K,2)
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.scatter(
                    tokens_2d[:, 0].numpy(),
                    tokens_2d[:, 1].numpy(),
                    s=5,
                    alpha=0.2,
                    label="tokens"
                )
                ax.scatter(
                    centers_2d[:, 0].numpy(),
                    centers_2d[:, 1].numpy(),
                    s=40,
                    alpha=0.9,
                    marker="x",
                    label="centers"
                )
                ax.set_title(f"RBF Gate PCA (layer {layer_id}, epoch {epoch})")
                ax.legend(loc="best", fontsize=8)
                ax.grid(True, alpha=0.3)

                writer.add_figure(
                    tag=f"rbf/layer_{layer_id}/pca_tokens_centers",
                    figure=fig,
                    global_step=epoch
                )
                # 也可保存一份 png 到本地 analysis 目录，方便离线看
                fig_path = save_root / f"layer{layer_id}_epoch{epoch}.png"
                fig.savefig(fig_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
        except Exception as e:
            # 万一 PCA / 画图炸了，不影响训练
            print(f"[warn] PCA plot failed for layer {layer_id} at epoch {epoch}: {e}")

        # ---------- 5) 质心 & sigma 更新量直方图 ----------
        centers_curr = centers
        sigmas_curr = sigmas

        prev_c = getattr(gate, "prev_centers_for_delta", None)
        prev_s = getattr(gate, "prev_sigmas_for_delta", None)

        if prev_c is None or prev_s is None or \
           prev_c.shape != centers_curr.shape or prev_s.shape != sigmas_curr.shape:
            # 第一次没有前一 epoch，可以认为更新量为 0
            delta_centers = torch.zeros(centers_curr.size(0))
            delta_sigmas = torch.zeros(sigmas_curr.size(0))
        else:
            # 每个质心：L2(Δcenter_i)
            delta_centers = torch.norm(centers_curr - prev_c, dim=1)  # (K,)
            # 每个 sigma：|Δsigma_i|
            delta_sigmas = torch.abs(sigmas_curr - prev_s)            # (K,)

        writer.add_histogram(
            tag=f"rbf/layer_{layer_id}/center_delta_l2",
            values=delta_centers,
            global_step=epoch
        )
        writer.add_histogram(
            tag=f"rbf/layer_{layer_id}/sigma_delta_abs",
            values=delta_sigmas,
            global_step=epoch
        )

        # 更新“上一 epoch”的缓存
        gate.prev_centers_for_delta = centers_curr.clone()
        gate.prev_sigmas_for_delta = sigmas_curr.clone()

        layer_id += 1
