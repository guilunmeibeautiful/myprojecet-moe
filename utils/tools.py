import torch
from torch import optim
import torch.nn.functional as F
import random
import numpy as np
import os
import time
import torch.nn as nn
import logging
import math
from pathlib import Path
#from transformers import get_polynomial_decay_schedule_with_warmup
from torch.optim.lr_scheduler import ExponentialLR, CosineAnnealingLR, ReduceLROnPlateau, \
    SequentialLR, LambdaLR, LinearLR, StepLR, CosineAnnealingWarmRestarts
from collections import OrderedDict


# tqdm
def setup_tqdm():
    RED = "\033[31m"
    RESET = "\033[0m"
    bar_format = f"{RED}{{l_bar}}{{bar}}{RESET} {{n_fmt}}/{{total_fmt}}"
    return bar_format


# seed
def setup_environment(seed):
    # seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# device
def setup_devices(cfg):
    # device
    num_available = torch.cuda.device_count()
    print(f"Available GPUs in the system: {num_available}")
    if cfg.use_gpu and num_available >= 1:
        # if multi-GPU
        if not hasattr(cfg, "devices") or cfg.devices is None or len(cfg.devices) != num_available:
            cfg.devices = ",".join(map(str, list(range(num_available))))
            print("Update devices:", cfg.devices)
        if cfg.use_multi_gpu and num_available > 1:
            # Set multiple GPU visibility
            # os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cfg.devices))
            os.environ["CUDA_VISIBLE_DEVICES"] = cfg.devices
            # Fix the primary device to the first visible GPU
            device = torch.device("cuda:0")
            print(f"Use multi-GPU: {cfg.devices}, main device: cuda:0")
            cfg.devices = list(map(int, cfg.devices.split(',')))
            print("当前CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "未设置"))
        else:
            # if Single GPU
            os.environ["CUDA_VISIBLE_DEVICES"] = str(0)
            device = torch.device(f"cuda:0")
            print(f"Use GPU: cuda:0")
    else:
        device = torch.device("cpu")
        print("Use CPU")
    logging.info(f"device: {device}, gpu_ids: {cfg.devices}")
    return device, cfg.devices


# mse 和 mae 混合
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
        self.alpha = alpha

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        mae_loss = self.mae(pred, target)
        return mse_loss + self.alpha * mae_loss


# criterion
def setup_criterion():
    criterion = CombinedLoss(alpha=1.0)
    # criterion = nn.MSELoss(reduction='mean')
    # criterion = nn.HuberLoss(delta=1.0) # delta越大越像mse，越小越像mae
    return criterion


# 模型参数总量计算
def count_module_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# 打印模块参数量
def print_model_parameters(model):
    """
    打印模型的模块、可训练参数、非可训练参数和总参数。
    Args:
        model (nn.Module): PyTorch 模型。
    """
    print(f"{'Module':<65} | {'Trainable':>15} | {'Non-trainable':>15} | {'Total':>15}")
    print("-" * 115)
    total_params = 0
    total_trainable_params = 0
    # 使用 OrderedDict 保持模块的原始顺序
    module_params = OrderedDict()
    # 遍历所有模块
    for name, module in model.named_modules():
        # 我们只计算直接属于当前模块的参数，不递归到子模块
        # 这样可以避免重复计算
        params = sum(p.numel() for p in module.parameters(recurse=False))
        trainable_params = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
        # 缓冲区 (buffers) 通常是不可训练的，例如 BatchNorm 的 running_mean
        buffers = sum(b.numel() for b in module.buffers(recurse=False))
        non_trainable_params = params - trainable_params + buffers
        # 只有当模块本身有参数或缓冲区时才记录
        if params + buffers > 0:
            # 对于根模块，名称可能为空
            module_name = name if name else 'model (root)'
            module_params[module_name] = {
                'trainable': trainable_params,
                'non_trainable': non_trainable_params,
                'total': params + buffers
            }
    # 打印每个模块的参数信息
    for name, params_dict in module_params.items():
        print(
            f"{name:<65} | {params_dict['trainable']:>15,} | {params_dict['non_trainable']:>15,} | {params_dict['total']:>15,}")
        total_trainable_params += params_dict['trainable']
    # 计算总参数
    total_params = sum(v['total'] for v in module_params.values())
    total_non_trainable_params = total_params - total_trainable_params
    print("-" * 115)
    print(f"{'TOTAL':<65} | {total_trainable_params:>15,} | {total_non_trainable_params:>15,} | {total_params:>15,}")
    print("-" * 115)


# optimizer
def setup_optimizer(cfg, model):
    # -----adam
    #optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    # -----adamW
    # 构建参数组，接受字典列表
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'bias' in name or 'LayerNorm.weight' in name or 'BatchNorm.weight' in name:
                no_decay_params.append(param)  # 不加正则
            else:
                decay_params.append(param)  # 加正则
    param_groups = [
        {'params': decay_params, 'weight_decay': cfg.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]
    optimizer = optim.AdamW(param_groups, lr=cfg.learning_rate)
    return optimizer


def get_polynomial_decay_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    power: float = 1.0,
):
    """
    一个简单版的 Warmup + Polynomial Decay 调度器：
      - 前 num_warmup_steps：学习率从 0 线性升到 base_lr
      - 之后：按 (1 - progress)**power 从 base_lr 衰减到 0
    这里实现的是最常见的 lr_end = 0 的情况。
    """

    def lr_lambda(current_step: int):
        # Warmup 阶段：0 -> 1
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        # Decay 阶段：1 -> 0
        if current_step >= num_training_steps:
            return 0.0

        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        # Polynomial decay: (1 - progress) ** power
        return max(0.0, (1.0 - progress) ** power)

    return LambdaLR(optimizer, lr_lambda)


# scheduler
def setup_scheduler(cfg, optimizer, dataloader):
    """
        调度器调用位置：
        按step更新（选项4、5、6）：每个batch后调用 scheduler.step()。
        按epoch更新（选项0、1、2）：每个epoch后调用 scheduler.step()。
        ReduceLROnPlateau（选项3）：每个epoch后调用 scheduler.step(val_loss)。
    """
    # 每个 epoch 真实的 optimizer.step 次数
    accumulate_step = getattr(cfg, "accumulate_step", 1)
    steps_per_epoch = math.ceil(len(dataloader) / accumulate_step)
    total_steps = cfg.epochs * steps_per_epoch

    # 定义线性Warmup+衰减的辅助函数

    def get_linear_schedule_with_warmup():
        """生成线性Warmup+线性衰减的LambdaLR调度器"""

        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - num_warmup_steps)))

        return LambdaLR(optimizer, lr_lambda)

    if cfg.lr_scheduler == '0':
        # 每隔固定步数（step_size,以epoch为单位）将学习率乘以衰减因子
        scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    elif cfg.lr_scheduler == '1':
        # 定义指数衰减调度器
        scheduler = ExponentialLR(optimizer, gamma=0.99)
    elif cfg.lr_scheduler == '2':
        # 使用 CosineAnnealingLR 调度器
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=0)
    elif cfg.lr_scheduler == '3':
        # 优化器设置有两个参数组
        num_param_groups = len(optimizer.param_groups)  # 应该等于 2
        # 为每个参数组指定最小学习率
        min_lr_list = [1e-6] * num_param_groups
        # 使用 ReduceLROnPlateau 调度器
        scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.1, min_lr=min_lr_list)
    elif cfg.lr_scheduler == '4':
        # 定义多项式衰减与预热调度器
        num_warmup_steps = total_steps // 10
        scheduler = get_polynomial_decay_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
            lr_end=1e-7,  # minimum learning rate
            power=2.0  # exponent of polynomial decay
        )
    # 选项5：余弦退火 + Warmup（改进版）
    elif cfg.lr_scheduler == '5':
        warmup_epochs = 5  # Warmup持续5个epoch
        warmup_steps = warmup_epochs * len(dataloader)  # Warmup总steps数

        # Warmup阶段：学习率从初始值的1%线性增长到100%
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        # 余弦退火阶段：T_max为剩余epoch数对应的steps
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,  # 总steps减去Warmup steps
            eta_min=1e-7
        )
        # 组合调度器
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps]  # Warmup结束后切换为余弦退火
        )
    # 选项6：Warmup + 线性衰减
    elif cfg.lr_scheduler == '6':
        num_warmup_steps = total_steps // 10  # Warmup占10%的训练步
        scheduler = get_linear_schedule_with_warmup()
    else:
        scheduler = None
    return scheduler


# checkpoints
def setup_checkpoints():
    # root
    project_root = Path(__file__).resolve().parent.parent
    # checkpoints path
    checkpoints_dir = project_root / 'checkpoints'
    # create checkpoints
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    #print(f"The 'checkpoints' directory has been created at: {checkpoints_dir}")
    return checkpoints_dir


# logging
def setup_logging(cfg):
    # Set up logging configuration
    project_root = Path(__file__).resolve().parent.parent
    log_dir = project_root / 'logging' / cfg.name
    log_dir.mkdir(parents=True, exist_ok=True)  # parents=True enables the creation of multiple levels of directories
    current_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_filename = log_dir / f"training_log_{current_time}.txt"
    logging.basicConfig(filename=str(log_filename), level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info("Logging setup complete.")
    # configs logging
    msg = ""
    for key, value in vars(cfg).items():
        if key not in ['seed', 'use_gpu', 'use_multi_gpu', 'devices', 'num_workers']:
            msg += f"\t{key}: {value}\n"
    logging.info(f"configs:\n{msg}"f"{'-' * 50}")
    #logging.info()


class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    RESET = '\033[0m'
    
    
class EpochLogger:
    def __init__(self):
        self.previous_train_loss = float('inf')
        self.previous_valid_loss = float('inf')
        self.previous_test_for_val_loss = float('inf')

    def log_epoch(self, train_time, valid_time, test_for_val_time, avg_train_loss, avg_valid_loss, avg_test_for_val_loss, epoch):
        time_metrics = {
            'train_time': train_time,
            'valid_time': valid_time,
            'test_for_val_time': test_for_val_time
        }
        train_symbol = '-' if avg_train_loss < self.previous_train_loss else '+'
        valid_symbol = '-' if avg_valid_loss < self.previous_valid_loss else '+'
        test_for_val_symbol = '-' if avg_test_for_val_loss < self.previous_test_for_val_loss else '+'
        self.previous_train_loss = avg_train_loss
        self.previous_valid_loss = avg_valid_loss
        self.previous_test_for_val_loss = avg_test_for_val_loss
        log_msg = (
            f"Epoch {epoch + 1:03d} | "
            f"Train: {avg_train_loss:.5f} ({time_metrics['train_time']:.2f}s) | "
            f"Valid: {avg_valid_loss:.5f} ({time_metrics['valid_time']:.2f}s) | "
            f"test_for_val: {avg_test_for_val_loss:.5f} ({time_metrics['test_for_val_time']:.2f}s) | "
            f'train: {train_symbol}, valid: {valid_symbol}, test_for_val_time: {test_for_val_symbol}'
        )
        logging.info(log_msg)


# EarlyStopping
class EarlyStopping:
    def __init__(self, patience=5, delta=0.0001):
        """
        :param patience: Number of epochs to wait for improvement in validation performance
        :param delta: The minimum change in improvement, considered an improvement only if
                        the validation performance increases by more than delta
        """
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        # if it's the first run, initialize
        if self.best_score is None:
            self.best_score = val_loss
        # If the current loss is better than the best loss
        elif val_loss < self.best_score - self.delta:
            self.best_score = val_loss
            self.counter = 0  # reset the counter
        else:
            self.counter += 1  # If there is no improvement, increment the counter
            if self.counter >= self.patience:
                self.early_stop = True


# pos_encoding
def PositionalEncoding(q_len, d_model, normalize=True):
    pe = torch.zeros(q_len, d_model)
    position = torch.arange(0, q_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    if normalize:
        pe = pe - pe.mean()
        pe = pe / (pe.std() * 10)
    return pe


def Coord2dPosEncoding(q_len, d_model, exponential=False, normalize=True, eps=1e-3, verbose=False):
    x = .5 if exponential else 1
    i = 0
    for i in range(100):
        cpe = 2 * (torch.linspace(0, 1, q_len).reshape(-1, 1) ** x) * (
                    torch.linspace(0, 1, d_model).reshape(1, -1) ** x) - 1
        print(f'{i:4.0f}  {x:5.3f}  {cpe.mean():+6.3f}', verbose)
        if abs(cpe.mean()) <= eps:
            break
        elif cpe.mean() > eps:
            x += .001
        else:
            x -= .001
        i += 1
    if normalize:
        cpe = cpe - cpe.mean()
        cpe = cpe / (cpe.std() * 10)
    return cpe


def Coord1dPosEncoding(q_len, exponential=False, normalize=True):
    cpe = (2 * (torch.linspace(0, 1, q_len).reshape(-1, 1) ** (.5 if exponential else 1)) - 1)
    if normalize:
        cpe = cpe - cpe.mean()
        cpe = cpe / (cpe.std() * 10)
    return cpe


def positional_encoding(mode, learnable, position_len, d_model):
    # Positional encoding Factory Function, 创建并返回一个特定类型的位置编码（Positional Encoding）
    if mode is None:
        W_pos = torch.empty((position_len, d_model))  # 不使用位置编码（用于实验对比）
        nn.init.uniform_(W_pos, -0.02, 0.02)
        learnable = False
    # pe == 'zero' / 'zeros' / 'normal' / 'gauss' / 'uniform': 可学习的位置编码
    #'zeros' 创建一个完整的 [q_len, d_model] 张量。
    #'zero', 'normal', 'uniform' 创建一个 [q_len, 1] 的张量。这种张量在与词嵌入相加时，会利用广播（Broadcasting）机制，
    # 将这个单一维度的位置信息复制 d_model 次，应用到整个嵌入向量上。
    #它们都使用不同的随机分布进行初始化（均匀分布或正态分布）。
    #这些选项的有效性完全依赖于 learn_pe 参数被设为 True，
    elif mode == 'zero':
        W_pos = torch.empty((position_len, 1))
        nn.init.uniform_(W_pos, -0.02, 0.02)
    elif mode == 'zeros':
        W_pos = torch.empty((position_len, d_model))
        nn.init.uniform_(W_pos, -0.02, 0.02)
    elif mode == 'normal' or mode == 'gauss':
        W_pos = torch.zeros((position_len, 1))
        torch.nn.init.normal_(W_pos, mean=0.0, std=0.1)
    elif mode == 'uniform':
        W_pos = torch.zeros((position_len, 1))
        nn.init.uniform_(W_pos, a=0.0, b=0.1)
    # pe == 'lin1d' / 'exp1d' / 'lin2d' / 'exp2d': 基于坐标的编码. lin 表示线性递增（如 0, 1, 2...），exp 表示指数递增
    # 这些通常是根据数学公式计算出来的，因此一般设 learn_pe=False。
    elif mode == 'lin1d':
        W_pos = Coord1dPosEncoding(position_len, exponential=False, normalize=True)
    elif mode == 'exp1d':
        W_pos = Coord1dPosEncoding(position_len, exponential=True, normalize=True)
    elif mode == 'lin2d':
        W_pos = Coord2dPosEncoding(position_len, d_model, exponential=False, normalize=True)
    elif mode == 'exp2d':
        W_pos = Coord2dPosEncoding(position_len, d_model, exponential=True, normalize=True)
    # 经典的正弦/余弦位置编码, learn_pe=False
    elif mode == 'sin_cos':
        W_pos = PositionalEncoding(position_len, d_model, normalize=True)
    else:
        raise ValueError(f"{mode} is not a valid embedding_mode (positional encoder. Available types: "
                         f"'gauss'=='normal', 'zeros', 'zero', uniform', 'lin1d', 'exp1d', 'lin2d', 'exp2d', "
                         f"'sin_cos', None.)")
    return nn.Parameter(W_pos, requires_grad=learnable)


# RoPE
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # shape [end, dim/2]
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xq_complex = torch.view_as_complex(xq_)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(0)
    xq_rotated = xq_complex * freqs_cis
    xq_out = torch.view_as_real(xq_rotated)
    xq_out = xq_out.flatten(3)
    return xq_out.type_as(xq)


# -----分歧损失
# moe中调用
def cos2_decorrelation_loss(U: torch.Tensor):
    """
    U: [B, K, D]  —— 同一批 token 被 top-k 专家处理后的输出
    返回：标量张量（带梯度），为所有 token、所有专家对的 cos^2 的平均
    """
    K = U.size(1)
    assert K > 1, "top-1,无法计算相似度"
    # 去中心化 & 归一化
    Uc = U - U.mean(dim=-1, keepdim=True)
    Uc = Uc / (Uc.norm(dim=-1, keepdim=True) + 1e-8)
    # Gram: [B, K, K]
    G = torch.einsum('bkd,bqd->bkq', Uc, Uc)
    mask = ~torch.eye(K, dtype=torch.bool, device=Uc.device)
    return (G[..., mask] ** 2).mean(), G.size(0)


# train里汇总所有 Encoder 层里的 moe 辅助损失，train里调用
def sum_decorr_losses(model):
    vals = []
    for layer in model.layers:
        moe = layer.moe
        v = getattr(moe, "_decorr_loss", None)
        if v is not None:
            vals.append(v)
            layer.moe._last_decorr_loss = None  # 保持你的复位语义
    if not vals:
        return None
    # 关键：做层间平均，避免随着深度线性放大
    return torch.stack(vals, dim=0).mean()


# -----均衡损失
# moe中调用
def compute_balance_loss(
        logits_softmax: torch.Tensor,
        topk_indices: torch.Tensor,
        num_experts: int
) -> torch.Tensor:
    """
    计算 Switch Transformer 的“主流”负载均衡损失 (L_Switch = fi * pi)。
    Args:
        logits_softmax (torch.Tensor): 形状 [N, E] 的 softmax 输出 (pi)。
        topk_indices (torch.Tensor): 形状 [N, k] 的硬路由决策。
        num_experts (int): 专家总数 E。
    Returns:
        torch.Tensor: 标量损失（带梯度）。
    """
    N, E = logits_softmax.shape
    k = topk_indices.shape[1]
    # 1. 计算 P (pi): 平均门控意图
    # 形状: [E]
    P = logits_softmax.mean(dim=0)
    # 2. 计算 f (fi): 实际负载百分比
    # topk_indices.flatten() 形状为 [N*k] (这是必要的)
    counts = torch.bincount(
        topk_indices.flatten(),
        minlength=num_experts
    )
    # f = 实际被选中的总次数 / 理论上被选中的总次数 (N*k)
    f = counts / (N * k)
    # 3. 计算 L_Switch = sum(f * P)
    #    f 是“死”的（无梯度），P 是“活”的（有梯度）
    loss = torch.sum(f * P)
    # 4. 乘以 E 来放大损失值 (如 Switch 论文所述)
    return loss * num_experts, P, f


# train里调用
def sum_balance_losses(model):
    """
    在 train.py 中调用，用于收集并平均所有 MoE 层的“负载均衡”辅助损失。
    这严格镜像了 sum_decorr_losses 的逻辑。
    """
    vals = []
    for layer in model.layers:  # 假设 model.layers 是 Encoder_Layer 列表
        moe = layer.moe
        # 1. 安全地获取“暂存”的负载均衡损失
        v = getattr(moe, "_balance_loss", None)
        if v is not None:
            # v 是一个标量张量（已经是加权平均过的）
            vals.append(v)
            # 2. 立即清空“信箱”，为下一个 step 准备
            #    (这会触发 MoE.forward 开头的 .clear() 逻辑)
            layer.moe._balance_loss = None
    if not vals:
        return None
    # 3. 在所有层之间取平均，防止损失随深度线性增加
    return torch.stack(vals, dim=0).mean()


# -----【新增】token 级路由熵损失（鼓励每个 token 的路由更尖锐/有个性）-----
def compute_entropy_loss(
        logits: torch.Tensor,
        eps: float = 1e-9
) -> torch.Tensor:
    """
    计算 token 级门控熵损失：
      - 对每个 token 的路由分布 p_i = softmax(logits_i)
      - 计算其熵 H_i = -sum_j p_ij * log(p_ij)
      - 对所有 token 取平均，得到标量损失。

    注意：
        输入是“门控最终 logits”，在函数内部进行 softmax。
    Args:
        logits (torch.Tensor): 形状 [N, E] 的门控 logits（未归一化）。
        eps (float): 数值稳定性用的小常数。
    Returns:
        torch.Tensor: 标量熵损失（越大表示越“均匀/纠结”，可在总损失中加权后最小化以鼓励尖锐）。
    """
    # 转为概率分布
    probs = F.softmax(logits, dim=-1)          # [N, E]
    log_probs = torch.log(probs + eps)         # 避免 log(0)

    # 每个 token 的熵: H_i = -sum_j p_ij * log p_ij
    entropy_per_token = -(probs * log_probs).sum(dim=-1)  # [N]

    # 在所有 token 上取平均
    H = entropy_per_token.mean()               # 标准熵 ∈ [0, ln(E)]
    E = logits.size(-1)
    H_norm = H / (math.log(E) + 1e-9)          # 归一化到 [0,1]

    return H_norm


def sum_entropy_losses(model):
    """
    在 train.py 中调用，用于收集并平均所有 MoE 层的“token 级熵”辅助损失。
    逻辑与 sum_balance_losses / sum_decorr_losses 一致。
    """
    vals = []
    for layer in model.layers:  # 假设 model.layers 是 Encoder_Layer 列表
        moe = layer.moe
        v = getattr(moe, "_entropy_loss", None)
        if v is not None:
            vals.append(v)
            # 清空，避免下一个 step 重复使用旧值
            layer.moe._entropy_loss = None
    if not vals:
        return None
    return torch.stack(vals, dim=0).mean()



# ===【新增】重置所有 MoE 层的 usage 计数器 ===
def reset_moe_usage_counters(model: nn.Module):
    """
    在每个 train step 开始前调用：
        reset_moe_usage_counters(core_model)
    """
    from src.own import MoE   # 延迟导入，避免在模块级别形成循环
    for m in model.modules():
        if isinstance(m, MoE):
            m.reset_usage_counters()


# ===【修改版】收集部分 MoE 层的 usage 统计（只要 2/3 深度层 + 最后一层）===
def collect_moe_usage_stats(model: nn.Module, total_num_layers: int = 6):
    """
    只统计两层：
      - 深度约为 2/3 的那一层
      - 最后一层

    返回一个 list，每个元素是：
        {
            "layer_id": int,                    # 0-based 层号
            "topk_counts": Tensor[top_k, num_experts],
            "total_counts": Tensor[num_experts],
        }
    """
    from src.own import MoE   # 同样在函数内部导入
    # ---- 计算要保留的 layer 索引（0-based）----
    if total_num_layers <= 0:
        return []

    # 1-based: 两个目标层是 floor(2/3 L) 和 L
    # 换成 0-based：floor(2/3 L) - 1  和  L - 1
    two_thirds_1based = max(1, int(total_num_layers * 2 / 3))  # 至少为 1
    two_thirds_idx = two_thirds_1based - 1
    last_idx = total_num_layers - 1

    # 边界保护
    two_thirds_idx = max(0, min(two_thirds_idx, total_num_layers - 1))
    last_idx = max(0, min(last_idx, total_num_layers - 1))

    target_layer_ids = {two_thirds_idx, last_idx}

    stats = []
    layer_id = 0
    for m in model.modules():
        if isinstance(m, MoE):
            if layer_id in target_layer_ids:
                stats.append({
                    "layer_id": layer_id,
                    "topk_counts": m.expert_topk_counts.detach().cpu().clone(),
                    "total_counts": m.expert_total_counts.detach().cpu().clone(),
                })
            layer_id += 1

    return stats



# 断言moe各层的辅助损失计算次数正确与否
def assert_moe(model, configs):
    for layer in model.layers:
        moe = layer.moe
        if configs.balance_loss_weight > 0.0:
            if moe.count_balance != 1:
                print(moe.count_balance)
            assert moe.count_balance == 1, "error: 负载均衡辅助损失计算多次"
            moe.count_balance = 0
        if configs.decorr_weight > 0.0:
            assert moe.count_decorr == 1, "error: 分歧辅助损失计算多次"
            moe.count_decorr = 0
            
            
import torch
import numpy as np

def log_moe_distribution_stats(writer, model, epoch, target_layers=None):
    # ... (前面的代码保持不变) ...
    from src.own import MoE

    if hasattr(model, 'module'):
        model = model.module

    layer_id = 0
    for name, m in model.named_modules():
        if isinstance(m, MoE):
            if target_layers is not None and layer_id not in target_layers:
                layer_id += 1
                continue

            if getattr(m, 'last_P_dist', None) is not None:
                num_experts = m.num_experts
                P = m.last_P_dist.float().cpu().numpy()
                f = m.last_f_dist.float().cpu().numpy()

                # 1. 记录标准差 (你已经有的)
                writer.add_scalars(f"moe_stats/layer_{layer_id}/std_dev",
                                   {"Prob_std": P.std(), "Freq_std": f.std()}, epoch)

                # =======================================================
                # 【新增】这里就是你要的“6个数字”！
                # =======================================================
                
                # 2. 记录每个专家具体的 P 值 (应该都在 0.16 附近)
                p_dict = {f"Exp_{i}": P[i] for i in range(num_experts)}
                writer.add_scalars(f"moe_detail/layer_{layer_id}/Prob_Values", p_dict, epoch)

                # 3. 记录每个专家具体的 f 值 (应该都在 0.16 附近)
                f_dict = {f"Exp_{i}": f[i] for i in range(num_experts)}
                writer.add_scalars(f"moe_detail/layer_{layer_id}/Freq_Values", f_dict, epoch)
                
                # =======================================================

                # 控制台打印 (防止你不想切 TensorBoard)
                print(f"[Layer {layer_id}] P: {np.round(P, 4)}")
                print(f"[Layer {layer_id}] f: {np.round(f, 4)}")

            layer_id += 1