import torch
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time
import matplotlib.pyplot as plt
import io
from PIL import Image
import torchvision.transforms.functional as TF


# tensorboard
def setup_tensorboard(cfg):
    root = Path(__file__).parent.parent
    date_format = '%Y%m%d_%H%M%S'
    log_dir = root / 'analysis' / f"tensorboard_{cfg.name}" / f"tensorboard_logs_{time.strftime(date_format, time.localtime())}"
    log_dir.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    writer = SummaryWriter(log_dir=log_dir)
    return writer


# ===【新增】把 MoE usage_stats 画到 TensorBoard ===
def log_moe_usage_to_tensorboard(
    writer: SummaryWriter,
    usage_stats,
    epoch: int
):
    """
    usage_stats: 来自 collect_moe_usage_stats 的 list[dict]
      dict 结构:
        {
            "layer_id": int,                        # 0-based
            "topk_counts": Tensor[top_k, num_experts],
            "total_counts": Tensor[num_experts],
        }
    """
    if usage_stats is None:
        return

    for stat in usage_stats:
        layer_id = stat["layer_id"]
        total_counts = stat["total_counts"]    # [num_experts]
        topk_counts = stat["topk_counts"]      # [top_k, num_experts]

        # 转成 1D CPU 张量
        total_counts = total_counts.view(-1).cpu()
        num_experts = total_counts.numel()

        # ---------- 1) 总选择数: expert_total_counts ----------
        total_dict = {
            f"expert_{e}": total_counts[e].item()
            for e in range(num_experts)
        }
        writer.add_scalars(
            f"moe/layer_{layer_id}/total_counts",
            total_dict,
            epoch
        )

        # ---------- 2) top1 / top2 选择数 ----------
        if topk_counts is not None and topk_counts.numel() > 0:
            topk_counts = topk_counts.cpu()
            top_k, num_experts_k = topk_counts.shape
            assert num_experts_k == num_experts, "topk_counts 与 total_counts 维度不一致"

            # top1
            top1 = topk_counts[0]  # [num_experts]
            top1_dict = {
                f"expert_{e}": top1[e].item()
                for e in range(num_experts)
            }
            writer.add_scalars(
                f"moe/layer_{layer_id}/top1_counts",
                top1_dict,
                epoch
            )

            # top2（如果有）
            if top_k > 1:
                top2 = topk_counts[1]
                top2_dict = {
                    f"expert_{e}": top2[e].item()
                    for e in range(num_experts)
                }
                writer.add_scalars(
                    f"moe/layer_{layer_id}/top2_counts",
                    top2_dict,
                    epoch
                )



