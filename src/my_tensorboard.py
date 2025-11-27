import torch
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time
import matplotlib.pyplot as plt
import io
from PIL import Image
import torchvision.transforms.functional as TF

# [!!] 导入您在 model.py 中定义的 MoE 和 Gate 类
# 确保此脚本可以找到 src.own 模块
try:
    from src.own import MoE, Gate
except ImportError:
    print("Warning: Could not import MoE/Gate from src.own. Ensure file path is correct.")


    # 定义占位符以便类型提示通过
    class MoE:
        pass


    class Gate:
        pass


# tensorboard
def setup_tensorboard(cfg):
    root = Path(__file__).parent.parent
    date_format = '%Y%m%d_%H%M%S'
    log_dir = root / 'experiments' / f"{cfg.name}" / f"tensorboard_logs_{time.strftime(date_format, time.localtime())}"
    log_dir.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    writer = SummaryWriter(log_dir=log_dir)
    return writer


# 回调类
class MoELoggingCallback:
    """
    一个回调类，用于封装 MoE 模块的所有复杂日志记录。
    (已根据 1000-step 需求更新)
    """

    def __init__(self, writer: SummaryWriter,
                 moe_module: MoE,  # <-- [!!] 接收 MoE 模块
                 gate_module: Gate,  # <-- [!!] 接收 Gate 模块
                 num_experts: int):
        self.writer = writer
        self.moe = moe_module
        self.gate = gate_module
        self.num_experts = num_experts

        # 内部状态，用于累积 Epoch 统计
        self._epoch_stats = {
            'exploit': [],
            'explore': [],
            'noise': []
        }

    def _reset_epoch_stats(self):
        """在每个 epoch 结束时重置累加器"""
        for k in self._epoch_stats:
            self._epoch_stats[k] = []

    def _matrix_to_heatmap(self, matrix: torch.Tensor) -> torch.Tensor:
        """
        (此函数保持不变)
        一个辅助函数，使用 matplotlib 将距离矩阵转换为 TensorBoard 可以记录的图像张量。
        """
        if matrix.ndim != 2:
            return torch.zeros(3, 100, 100)

        fig, ax = plt.subplots()
        matrix_cpu = matrix.cpu().numpy()
        im = ax.imshow(matrix_cpu, cmap='viridis', interpolation='nearest')
        fig.colorbar(im, ax=ax)
        ax.set_title("Inter-Centroid Distances")

        # 将图像渲染到内存缓冲区
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)

        # 将 PNG 缓冲区转换为 PyTorch 张量
        image = Image.open(buf)
        return TF.to_tensor(image)

    @torch.no_grad()
    def log_step(self, global_step: int, epoch: int):
        """
        在每个训练步骤后调用。
        负责累积 epoch 统计数据和记录前 1000 步的详细信息。
        """

        gate = self.gate
        moe = self.moe

        # --- 任务 1 (部分): 累积 Epoch 统计 ---
        if gate.last_exploitation is not None:
            self._epoch_stats['exploit'].append(gate.last_exploitation.mean())
        if gate.last_exploration is not None:
            self._epoch_stats['explore'].append(gate.last_exploration.mean())
        if gate.last_noise is not None:
            self._epoch_stats['noise'].append(gate.last_noise.mean())

        # --- [!! 改动点 !!] ---
        # --- 任务 2: 记录前 1000 步的详细信息 ---
        if global_step <= 1000:  # <-- [!!] 改动 1: 范围从 100 扩大到 1000

            # [!!] 改动 2: 日志标签重命名
            # 1. 利用、探索、噪声的均值 (逐-Step)
            if gate.last_exploitation is not None:
                self.writer.add_scalar("Train_Step_0-1000/1_Exploitation_Mean", gate.last_exploitation.mean(),
                                       global_step)
            if gate.last_exploration is not None:
                self.writer.add_scalar("Train_Step_0-1000/2_Exploration_Mean", gate.last_exploration.mean(),
                                       global_step)
            if gate.last_noise is not None:
                self.writer.add_scalar("Train_Step_0-1000/3_Noise_Mean", gate.last_noise.mean(), global_step)

            # 2. 各个专家的选择情况 (逐-Batch) (重命名)
            if moe.last_topk_indices is not None:
                indices_flat = moe.last_topk_indices.flatten()
                batch_counts = torch.bincount(indices_flat, minlength=self.num_experts)
                scalar_dict = {f"Expert_{i}": count for i, count in enumerate(batch_counts)}
                self.writer.add_scalars("Train_Step_0-1000/4_Expert_Selection_Batch", scalar_dict, global_step)

            # 3. 每个专家处理样本的类内方差 (逐-Batch) (重命名)
            if moe.last_x_flat is not None and moe.last_topk_indices is not None:
                x_flat = moe.last_x_flat
                topk_indices = moe.last_topk_indices

                for i in range(self.num_experts):
                    mask = torch.any(topk_indices == i, dim=1)
                    if mask.sum() > 1:
                        tokens_for_expert = x_flat[mask]
                        intra_variance = tokens_for_expert.var(dim=0).mean()
                        self.writer.add_scalar(f"Train_Step_0-1000/5_Intra_Expert_Var/Expert_{i}", intra_variance,
                                               global_step)

            # --- [!! 改动 3: 已移除 !!] ---
            # 4. (已移除) 步级的“各个专家质心的距离”。
            #    (根据您的新要求，此项仅在 epoch 级别记录)

    @torch.no_grad()
    def log_epoch(self, global_step: int, epoch: int):
        """
        在每个 epoch 结束时调用。
        负责记录聚合的 epoch 统计数据。
        """

        gate = self.gate

        # --- 任务 1: 记录 Epoch 聚合统计 ---
        # [!!] 改动 4: 日志标签重命名

        # 1. 利用、探索、噪声的 Epoch 均值
        if self._epoch_stats['exploit']:
            self.writer.add_scalar("Train_Epoch/1_Exploitation_Mean", torch.stack(self._epoch_stats['exploit']).mean(),
                                   epoch)
        if self._epoch_stats['explore']:
            self.writer.add_scalar("Train_Epoch/2_Exploration_Mean", torch.stack(self._epoch_stats['explore']).mean(),
                                   epoch)
        if self._epoch_stats['noise']:
            self.writer.add_scalar("Train_Epoch/3_Noise_Mean", torch.stack(self._epoch_stats['noise']).mean(),
                                   epoch)

        # 2. 各个专家的总选择数
        total_counts = gate.expert_count.detach()
        count_dict = {f"Expert_{i}": count for i, count in enumerate(total_counts)}
        # (您的请求 1.4: 专家选择总数)
        self.writer.add_scalars("Train_Epoch/4_Expert_Count_Total", count_dict, epoch)

        # 3. Epoch 结束时专家的质心距离
        centroids = gate.expert_centroid.detach()
        if centroids.shape[0] > 1:  # 仅在 num_experts > 1 时运行
            dists = torch.cdist(centroids, centroids)
            mean_dist = dists[dists > 0].mean()
            # (您的请求 1.5: 专家质心间距的值变化)
            self.writer.add_scalar("Train_Epoch/5_Centroid_Dist_Mean", mean_dist, epoch)

            # (可选，但推荐保留) 热力图
            heatmap_img = self._matrix_to_heatmap(dists)
            self.writer.add_image("Train_Epoch/5_Centroid_Dist_Matrix", heatmap_img, epoch)

            # (可选，但推荐保留) UMAP 投影
            self.writer.add_embedding(
                centroids,
                metadata=[f"Expert_{i}" for i in range(self.num_experts)],
                tag="Expert_Centroids",
                global_step=epoch
            )

        # 最后，重置 epoch 累加器
        self._reset_epoch_stats()