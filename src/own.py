import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import math
from typing import Any, Tuple, List, Dict
from torch.utils.checkpoint import checkpoint
from utils.revIN import RevIN
from einops import rearrange, repeat
#from utils.tools import positional_encoding, precompute_freqs_cis, apply_rotary_emb
from utils.tools import cos2_decorrelation_loss, positional_encoding, compute_balance_loss, compute_entropy_loss
from rotary_embedding_torch import RotaryEmbedding, apply_rotary_emb


# -------------------------------------------------------------------
# ---------------------------- embedding ----------------------------
# -------------------------------------------------------------------
"""
class ResBlock(nn.Module):
    def __init__(self, channels, depth, kernel_size, dropout_rate, seq_len):
        super().__init__()
        self.layers = nn.ModuleList()
        
        # 构建内部卷积层 (Path B)
        padding = (kernel_size - 1) // 2
        for _ in range(depth):
            self.layers.append(nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size, stride=1, padding=padding),
                nn.Dropout(dropout_rate), # 建议在卷积内部加一点 dropout
                nn.GELU() if _ < depth - 1 else nn.Identity() # 最后一层卷积后不立即激活，留给加和之后
            ))
        
        # LayerNorm 在时间维度上 (Last dimension)
        # Input shape: [Batch, Channels, Seq_Len]
        # LayerNorm(seq_len) 会对最后一个维度(Time)进行归一化
        self.norm = nn.LayerNorm(seq_len)
        self.activation = nn.GELU()

    def forward(self, x):
        # x: [Batch, Channels, Seq_Len]
        residual = x
        
        out = x
        for layer in self.layers:
            out = layer(out)
            
        # 1. 残差连接
        out = out + residual
        
        # 2. LayerNorm (在时间维度)
        out = self.norm(out)
        
        # 3. 最终激活
        out = self.activation(out)
        return out

class Embedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.layers = nn.ModuleList()
        
        # 获取配置
        seq_len = configs.seq_len
        dilation = configs.dilation
        global_network_depth = configs.global_network_depth
        local_network_depth = configs.local_network_depth
        hidden_channels = configs.hidden_channels
        kernel_size = 3
        dropout = configs.dropout if hasattr(configs, 'dropout') else 0.1
        
        self.actual_network_depth = 0
        
        # --- 初始通道扩展 ---
        self.channel_expander = nn.Conv1d(
            in_channels=1,
            out_channels=hidden_channels,
            kernel_size=1,
            stride=1,
            padding=0
        )
        # 注意：这里通常建议加个 Act，但为了保持你原逻辑，先不动
        self.layers.append(self.channel_expander) 

        # --- Global Loop ---
        for i in range(global_network_depth):
            # 计算这一层的参数
            if seq_len >= dilation:
                # 1. 构建残差块 (Local Loop 被封装在这里)
                # 包含 local_network_depth - 1 个卷积
                if local_network_depth > 1:
                    self.layers.append(
                        ResBlock(
                            channels=hidden_channels,
                            depth=local_network_depth - 1,
                            kernel_size=kernel_size,
                            dropout_rate=dropout,
                            seq_len=seq_len # 传入当前的时间长度用于 LayerNorm
                        )
                    )
                
                # 计算 Padding 逻辑 (保持你原有的复杂计算)
                remainder = seq_len % dilation
                p3 = (dilation - remainder) % dilation
                p2 = (dilation * (kernel_size - 1)) // 2
                
                # 2. 通道扩张卷积 (Channel Expansion)
                # 这部分改变了维度，不适合直接加简单的残差
                self.layers.append(
                    nn.Sequential(
                        nn.Conv1d(
                            in_channels=hidden_channels,
                            out_channels=dilation * hidden_channels,
                            kernel_size=kernel_size,
                            stride=1,
                            dilation=dilation,
                            padding=p2
                        ),
                        nn.GELU(), # 建议加上激活
                        nn.Dropout(dropout)
                    )
                )
                
                # 3. 池化 (Pooling)
                self.layers.append(
                    nn.MaxPool1d(
                        kernel_size=dilation,
                        stride=dilation,
                        padding=p3
                    )
                )
                
                # 更新状态变量
                seq_len = (seq_len + p3) // dilation
                hidden_channels = dilation * hidden_channels
                self.actual_network_depth += 1
            else:
                print(f"The actual number of network layers is: {i}")
                break
                
        self.output_seq_len = seq_len
        
        # 最后的投影层
        # 此时 x 的 shape 是 [Batch, final_channels, final_seq_len]
        # Linear 作用于最后一个维度，所以需要转置
        self.project = nn.Linear(self.output_seq_len, configs.d_model) 
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # [Batch, Seq_Len] -> [Batch, 1, Seq_Len]
        x = x.unsqueeze(1) 
        
        # 卷积网络前向传播
        for layer in self.layers:
            x = layer(x) 
            # ResBlock 内部处理了 Norm 和 Residual
            # Expansion 和 Pooling 照常执行
            
        # x: [Batch, Final_Channels, Final_Seq_Len]
        
        # --- 最后一步的处理逻辑 ---
        # 你的原代码：self.project 是 Linear(output_seq_len, d_model)
        # 这意味着你想把 "时间维度" 投影成 "d_model"
        
        # Linear 默认作用于最后一个维度
        # x: [Batch, Channels, Time] -> Linear -> [Batch, Channels, d_model]
        x = self.project(x) 
        
        x = self.activation(x)
        return self.dropout(x) # [chunk, final_channels, d_model],其中final_channels=initial_hidden_channels * (dilation ^ global_network_depth)
"""
class SEBlock(nn.Module):
    """ Squeeze-and-Excitation Block """
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        # 自动给重要的特征通道加权，不重要的抑制为0
        return x * y.expand_as(x)
    
    
class Embedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.layers = nn.ModuleList()
        
        for i in range(configs.num_resolution):  # n
            # 计算 padding 以保持时序长度不变 (Assuming stride=1)
            # padding = (dilation * (kernel_size - 1)) / 2
            p = (2**i * (3 - 1)) // 2 
            
            # 【修正1】拼写修正 nn.Sequential
            # 【修正2】两个 Conv 之间使用了 BN + GELU (符合你的上一条提问)
            layer = nn.Sequential(
                nn.Conv1d(in_channels=1,
                          out_channels=configs.num_embedding_kernels, # d
                          kernel_size=3,
                          stride=1,
                          dilation=2**i,
                          padding=p),
                # 【建议】Conv1d 后推荐用 BatchNorm1d，作用于 Channel 维度
                nn.BatchNorm1d(configs.num_embedding_kernels),
                #SEBlock(channel=configs.num_embedding_kernels), 
                nn.GELU(),
                nn.Conv1d(in_channels=configs.num_embedding_kernels,
                          out_channels=configs.num_embedding_kernels, # d
                          kernel_size=3,
                          stride=1,
                          dilation=2**i,
                          padding=p),
            )
            self.layers.append(layer)
        
        # 最后的激活
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        
        # 手动调用初始化
        #self._reset_parameters()

    def _reset_parameters(self):
        # 【修正3】正确的遍历方式
        # self.modules() 会递归遍历所有子层（包括 Sequential 内部的 Conv）
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                # 展平成 (out_ch, in_ch * k)，行正交
                nn.init.orthogonal_(m.weight.data, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias.data)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                # Norm 层一般初始化 weight为1, bias为0
                if m.weight is not None:
                    nn.init.ones_(m.weight.data)
                if m.bias is not None:
                    nn.init.zeros_(m.bias.data)

    def forward(self, x: torch.Tensor):
        # x: [Batch, Length] -> [Batch, 1, Length]
        x = x.unsqueeze(1) 
        
        temp = []
        for layer in self.layers:
            temp_x = layer(x)  # [Batch, d, Length]
            temp.append(temp_x)
            
        # 拼接所有尺度的特征
        x = torch.cat(temp, dim=1)  # dim=1 是 Channel 维度: [Batch, n*d, Length]
        
        x = self.activation(x)
        return self.dropout(x)

"""class Embedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        # P = int(((L_target - 1) * stride - L_in + dilation * (kernel_size - 1) + 1) / 2)
        self.layers = nn.ModuleList()
        for i in range(configs.num_resolution): # n
            p = (2**i * (3 - 1)) // 2 # (d * (k - 1)) // 2
            self.layers.append(
                nn.Conv1d(in_channels=1,
                            out_channels=configs.num_embedding_kernels, # d
                            kernel_size=3,
                            stride=1,
                            dilation=2**i,
                            padding=p) 
            )
        # 方案1: GELU
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        # 自定义初始化
        #self._reset_parameters()

    def _reset_parameters(self):
        for conv in self.layers:
            # conv.weight: (out_ch, in_ch, k)
            w = conv.weight
            # 展平成 (out_ch, in_ch * k)，行正交
            nn.init.orthogonal_(w.view(w.size(0), -1), 
                                gain=math.sqrt(2))  # GELU / ReLU 一般用 sqrt(2)

            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor):
        x = x.unsqueeze(-2) # chunk t -> chunk 1 t
        temp = []
        for layer in self.layers:
            temp_x = layer(x) # chunk 1 t -> chunk d t
            temp.append(temp_x)
        x = torch.cat(temp, dim=-2)  # chunk d t -> chunk n*d t
        x = self.activation(x)
        return self.dropout(x)"""


# -------------------------------------------------------------------
# ---------------------------- attention ----------------------------
# -------------------------------------------------------------------
# 多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self, configs, in_dim: int, d_model: int = 512, num_heads: int = 8):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        # Define Q/K/V projections here
        self.W_q = nn.Linear(in_dim, d_model)
        self.W_k = nn.Linear(in_dim, d_model)
        self.W_v = nn.Linear(in_dim, d_model)
        self.scale = self.d_k ** -0.5
        # Output projection after heads concatenation
        self.W_o = nn.Linear(d_model, in_dim)
        self.proj_dropout = nn.Dropout(configs.dropout)

    def forward(self, x, mask=None, rotary_emb=None):
        """
            Spatial:
                input : (chunk*n*d pn in_dim)
                return: (chunk*n*d pn in_dim)
            Channel:
                input : (chunk n*d d_m)
                return: (chunk n*d d_m)
        """
        # Spatial----Q K V: chunk*n*d num_heads pn d_k
        # Channel----Q K V: b num_heads n*d d_k
        Q = rearrange(self.W_q(x), 'b l (h d) -> b h l d', h=self.num_heads, d=self.d_k)
        K = rearrange(self.W_k(x), 'b l (h d) -> b h l d', h=self.num_heads, d=self.d_k)
        V = rearrange(self.W_v(x), 'b l (h d) -> b h l d', h=self.num_heads, d=self.d_k)
        # --- RoPE ---
        """if freqs_cis is not None:
            seq_len = Q.shape[2]
            # (重点) 切片并调用 apply_rotary_emb
            Q = apply_rotary_emb(Q, freqs_cis[:seq_len].to(Q.device))
            K = apply_rotary_emb(K, freqs_cis[:seq_len].to(K.device))
            Q = Q.contiguous()
            K = K.contiguous()"""

        # 此时传入rotary_emb=None代替freqs_cis
        if rotary_emb is not None:
            # Q K 形状为 (chunk, n_h, nd, d_k)
            # 库函数会自动处理设备和切片
            Q = rotary_emb.rotate_queries_or_keys(Q)
            K = rotary_emb.rotate_queries_or_keys(K)

        attn_mask = None
        attn_output = F.scaled_dot_product_attention( # flash attention，需要d_k是8的倍数
            Q, K, V,
            attn_mask=attn_mask,
            is_causal=False  # 如果是自回归模型 (如GPT)，设为 True
        )
        # output
        attn_output = rearrange(attn_output, 'b h l d -> b l (h d)')
        # Spatial----output: chunk*n*d pn in_dim
        # Channel----output: chunk n*d in_dim
        output = self.W_o(attn_output)
        return self.proj_dropout(output), None


# 空间注意力
class SpatialAttention(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        #padding = (configs.len_patch - (configs.d_model % configs.len_patch)) % configs.len_patch
        # Positional encoding 
        Pn = math.ceil((configs.d_model - configs.len_patch) / configs.stride) + 1
        padding =  (Pn - 1) * configs.stride + configs.len_patch - configs.d_model
        if padding:
            padding_left = padding // 2
            self.padding = nn.ConstantPad1d(padding=(padding_left, padding-padding_left), value=0)
        else:
            self.padding = nn.Identity()
        #Pn = (configs.d_model + padding) // configs.len_patch  # 计算 patch 的数量
        self.W_pos = positional_encoding(configs.embedding_mode, configs.learnable, Pn, configs.len_patch)
        # RoPE
        d_k = configs.d_model // configs.num_heads
        assert d_k % 2 == 0, "d_k 必须是偶数才能使用 RoPE"
        """self.register_buffer("freqs_cis", precompute_freqs_cis(
            dim=d_k,
            end=Pn
        ))"""

        self.rotary_emb = RotaryEmbedding(
            dim=d_k,
            cache_max_seq_len=Pn  
        )

        # attention
        self.att = MultiHeadAttention(configs=configs, in_dim=configs.len_patch, d_model=configs.d_model, num_heads=configs.num_heads)
        self.proj = nn.Linear(configs.d_model + padding, configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)

    def forward(self, x: torch.Tensor):
        """
            input : chunk n*d d_m
            return : chunk n*d d_m
        """
        x_shape = x.shape # chunk n*d d_m
        x = self.padding(x) # chunk n*d d_m+padding
        padded_len = x.size(2)
        # --- 优化在这里 ---
        # 1. 计算 patch 的数量
        #Pn = x.shape[-1] // self.configs.len_patch
        # 2. 直接使用 rearrange 进行 patch 化，避免 .unfold()
        #x = rearrange(x, 'chunk nd (pn l_p) -> (chunk nd) pn l_p',
        #              pn=Pn, l_p=self.configs.len_patch)
        # --- 优化结束 ---
        x = x.unfold(dimension=-1, size=self.configs.len_patch, step=self.configs.stride) # chunk n*d pn len_patch
        x = rearrange(x, 'chunk nd pn l_p -> (chunk nd) pn l_p') # chunk*n*d pn len_patch
        # 位置编码，可以试试旋转位置编码
        x = x + self.W_pos
        x = self.dropout(x)
        x, _ = self.att(x, rotary_emb=None)
        #x, _ = self.att(x, rotary_emb=self.rotary_emb)
        #x, _ = self.att(x, freqs_cis=self.freqs_cis) # chunk*n*d pn len_patch
        # A. 准备数据: 变成 [Batch, Len_Patch, Pn]
        x_for_fold = x.permute(0, 2, 1) 
        # B. 累加还原 (Summation)
        # output_size: (1, self.padded_len) -> 高度为1的图像
        x_sum = F.fold(
            x_for_fold, 
            output_size=(1, padded_len), 
            kernel_size=(1, self.configs.len_patch), 
            stride=(1, self.configs.stride)
        )
        # x_sum 形状: [Batch, 1, 1, padded_len] -> squeeze -> [Batch, padded_len]
        x_sum = x_sum.squeeze(1).squeeze(1)
        # C. 计算重叠次数 (Count Map)
        # 创建一个全是 1 的张量，形状和 x 一样，走一遍完全相同的 fold 流程
        ones = torch.ones_like(x_for_fold)
        x_count = F.fold(
            ones, 
            output_size=(1, padded_len), 
            kernel_size=(1, self.configs.len_patch), 
            stride=(1, self.configs.stride)
        )
        x_count = x_count.squeeze(1).squeeze(1)
        # D. 求平均 (Average)
        # 避免除以 0 (理论上不会有0，因为 padding 处也有值，但为了安全加 epsilon)
        x_out = x_sum / (x_count + 1e-8) # [(chunk * nd), padded_len]
        x = rearrange(x_out, '(chunk nd) pad_l -> chunk nd pad_l', chunk=x_shape[0])
        #x = rearrange(x, '(chunk nd) pn l_p -> chunk nd (pn l_p)', chunk=x_shape[0], nd=x_shape[1]) # chunk n*d d_m+padding
        x = self.proj(x) # chunk n*d d_m
        return x


# 通道注意力
class ChannelAttention(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        # attention
        self.att = MultiHeadAttention(in_dim=configs.d_model, d_model=configs.d_model, num_heads=configs.num_heads)

    def forward(self, x: torch.Tensor):
        """
            input : chunk n*d d_m
            return : chunk n*d d_m
        """
        x, attn_weights = self.att(x, rotary_emb=None) # chunk n*d d_m
        return x


# -------------------------------------------------------------------
# ------------------------------- MoE -------------------------------
# -------------------------------------------------------------------
class Gate(nn.Module):
    def __init__(self, configs, d_model: int, branches: int):
        super().__init__()
        self.configs = configs
        """# ------非线性门控------
        self.routing = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_model, bias=False),
            nn.GELU(),
            nn.Linear(configs.d_model, branches, bias=False)
        )
        # ------线性门控------
        self.linear2 = nn.Linear(configs.d_model, configs.num_experts)"""
        # ------RBF门控------
        self.input_dim = d_model
        self.num_rbf_neurons = configs.num_rbf_neurons
        self.num_experts = branches
        # 1. RBF 中心点 (c_i)，将其设置为可训练参数
        # 形状: (num_rbf_neurons, input_dim)
        self.centers = nn.Parameter(torch.randn(configs.num_rbf_neurons, d_model))
        # 形状: (num_rbf_neurons,)
        init_log_sigma = 0.0  # 对应 sigma = 1.0
        self.log_sigmas = nn.Parameter(
            torch.ones(self.num_rbf_neurons) * init_log_sigma +
            0.01 * torch.randn(self.num_rbf_neurons)  # 小扰动打破对称
        )
        # 3. 最后的线性层，将RBF特征映射到专家的logits
        # 输入维度是RBF神经元的数量，输出维度是专家的数量
        self.linear = nn.Linear(configs.num_rbf_neurons, configs.num_experts, bias=False)
        # sigma 的 clamp 范围（log 域）
        # 对应 σ 大致在 [0.3, 3] 左右，避免核过尖或过平。
        self.log_sigma_min = -1.2
        self.log_sigma_max = 0.3 # 原本1.2
        # ===【新增：RBF 可视化调试开关 & 缓存】===
        self.rbf_debug = getattr(configs, "rbf_debug", False)
        self.rbf_debug_max_tokens = getattr(configs, "rbf_debug_max_tokens", 2048) # 后面使用的是全部，所以这个暂时没用上
        # 这三个只用于分析，不进 state_dict
        self.last_x_sample = None      # (N_s, d) L2 归一化后的 token 表征
        self.last_centers = None       # (K, d) L2 归一化后的质心
        self.last_sigmas = None        # (K,)
        self.last_rbf_out_sample = None     # 【新增】(N_s, K) RBF 输出
        self.last_logits_sample = None      # 【新增】(N_s, E) 线性层输出 logits
        # 用于“上一 epoch”的中心 & sigma（算更新量）
        self.prev_centers_for_delta = None  # 【新增】(K, d)
        self.prev_sigmas_for_delta = None   # 【新增】(K,)
        # ===【新增结束】===
        
    @staticmethod
    def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        """
        对 x 在指定维度上做 L2 归一化：x / ||x||
        """
        return x / (x.norm(dim=dim, keepdim=True) + eps)

    def forward(self, x: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
        """
            input : N d_m
            return : N branches
        """
        N = x.size(0)
        K = self.num_rbf_neurons
        d = self.input_dim
        # ---- 1. L2 归一化 x 和 centers ----
        # 这样 ||x|| = ||c|| = 1，dist^2 ∈ [0, 4]，数值非常可控
        x_norm = self.l2_normalize(x, dim=-1)                   # (N, d)
        centers_norm = self.l2_normalize(self.centers, dim=-1)  # (K, d)
        # ---- 2. 处理 sigma（log_sigma -> sigma）并 clamp 一下防止极端值 ----
        log_sigmas = torch.clamp(self.log_sigmas,
                                 min=self.log_sigma_min,
                                 max=self.log_sigma_max)         # (K,)
        sigmas = torch.exp(log_sigmas)                           # (K,)
        inv_2sigma2 = 1.0 / (2.0 * sigmas.pow(2) + 1e-6)         # (K,)
        # 预先算好 c^2
        c2 = (centers_norm ** 2).sum(dim=1)                      # (K,) ~= 1
        x2 = (x_norm ** 2).sum(dim=1, keepdim=True)          # (N, 1) ~= 1
        xcT = x_norm @ centers_norm.t()                      # (N, K)
        # dist^2 = ||x||^2 + ||c||^2 - 2 x c^T ∈ [0, 4]
        dist2 = x2 + c2.unsqueeze(0) - 2.0 * xcT             # (N, K)
        # RBF: exp(-dist^2 / (2 sigma^2)) = exp(-dist2 * inv_2sigma2)
        rbf_out = torch.exp(-dist2 * inv_2sigma2.unsqueeze(0))  # (N, K)
        """# 存储每个块的结果
        outs = []
        for i in range(0, N, chunk_size): # chunk_size用于分块计算的块大小，以避免OOM.
            x_chunk = x[i:i + chunk_size]  # (chunk_size, d_m)
            # x^2
            x2 = (x_chunk ** 2).sum(dim=1, keepdim=True)  # (chunk_size, 1)
            # x c^T
            xcT = x_chunk @ self.centers.t()  # (chunk_size, num_rbf_neurons)
            # ||x-c||^2 = x2 + c2 - 2 xcT
            dist2 = x2 + c2.unsqueeze(0) - 2.0 * xcT  # (chunk_size, num_rbf_neurons)
            # RBF
            rbf = torch.exp(-dist2 * inv_2sigma2.unsqueeze(0))  # (chunk_size, num_rbf_neurons)
            outs.append(rbf)
        rbf_out = torch.cat(outs, dim=0)  # (N, num_rbf_neurons)"""
        logits = self.linear(rbf_out)  # (N, E)
        # ===【修改：RBF / logits / token 全量缓存，用于后续统计】===
        """if self.rbf_debug and self.training:
            with torch.no_grad():
                if N > 0:
                    # 不再随机采样，直接使用当前进入门控的全部 token
                    # token 表征（L2-normalized）
                    self.last_x_sample = x_norm.detach().cpu()          # (N, d)
                    # 对应的 RBF 输出
                    self.last_rbf_out_sample = rbf_out.detach().cpu()   # (N, K)
                    # 对应的 logits 输出
                    self.last_logits_sample = logits.detach().cpu()     # (N, E)
                else:
                    self.last_x_sample = None
                    self.last_rbf_out_sample = None
                    self.last_logits_sample = None
                # 质心 & sigma 完整保存（一般 K 很小）
                self.last_centers = centers_norm.detach().cpu()         # (K, d)
                self.last_sigmas = sigmas.detach().cpu()                # (K,)"""
        # ===【修改结束】===
        # 线性门控
        #logits = self.linear2(x)
        # 非线性门控
        #logits = self.routing(x)
        # 随机门控
        #logits = torch.rand(x.size(0), self.num_experts, device=x.device, dtype=x.dtype)
        return logits


# Expert
class Expert(nn.Module):
    """
        2. 规范化: 严格使用 nn.LayerNorm，因为它与动态批量大小(N1)兼容。
        3. 无 Shortcut: 模块内部没有 "+ x" 残差连接。
        4. 无 Final-Act: 最后一层 Norm 之后没有激活函数。
    """
    def __init__(self, d_model: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.lin1 = nn.Linear(d_model, d_ffn)
        self.ln = nn.LayerNorm(d_ffn)
        # 3. 激活函数
        self.activation = nn.GELU()
        # 4. Dropout
        self.dropout = nn.Dropout(dropout)
        # 5. 压缩层 (Down-projection)
        self.lin2 = nn.Linear(d_ffn, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
            input:  N1 d_model
            output: N1 d_model
        """
        x = self.lin1(x)
        # 2. 规范化
        x = self.ln(x)
        # 3. 激活
        x = self.activation(x)
        # 4. Dropout
        x = self.dropout(x)
        # 5. 压缩: [N1, d_ffn] -> [N1, d_model]
        x = self.lin2(x)
        return x


# shared expert
class ShardExpert(nn.Module):
    def __init__(self, configs, d_model: int) -> None:
        super().__init__()
        self.configs = configs
        self.num_shared_expert = 1
        self.layers = nn.ModuleList()
        for i in range(self.num_shared_expert):
            self.layers.append(Expert(d_model, configs.d_ffn, configs.dropout))
        
    def forward(self, x):
        out = 0
        for layer in self.layers:
            out = out + layer(x)
        return out / self.num_shared_expert
    
    
# MoE
class MoE(nn.Module):
    def __init__(self, configs, d_model: int):
        super().__init__()
        self.configs = configs
        self.num_experts = configs.num_experts
        self.gate = Gate(configs, d_model, configs.num_experts)
        self.top_k = configs.top_k
        self.experts = nn.ModuleList([Expert(d_model, configs.d_ffn, configs.dropout)
                                      for _ in range(configs.num_experts)])
        self.shared_expert = ShardExpert(configs, d_model)
        # -----分歧损失
        self.sample_ratio = getattr(configs, "decorr_sample_ratio", 0.02)  # 2% token
        self.max_samples = getattr(configs, "decorr_max_samples", 2048)  # 上限
        self.decorr_weight = getattr(configs, "decorr_weight", 0.0)
        self._decorr_loss = None
        self._decorr_vals = []
        self.decorr_flag = False
        self.num_total = configs.batch_size * configs.variables * configs.num_resolution * configs.num_embedding_kernels
        self.num_sample = int(min(self.max_samples, max(1, self.num_total * self.sample_ratio)))
        sampled_token_ids = torch.randperm(self.num_total)[:self.num_sample]  # 随机索引
        self.register_buffer('sampled_token_ids', sampled_token_ids)
        self.count_decorr = 0
        #self.last_chunkid =
        # --- 负载均衡损失
        self.balance_loss_weight = getattr(configs, "balance_loss_weight", 0.01)
        self._balance_loss = None
        self._balance_vals = []
        self.count_balance = 0
        # ===【新增】token 级熵损失（鼓励每个 token 路由更尖锐/有个性）===
        # 权重：和 balance 一样，从 configs 取，可默认为 0 表示先只监控不反传
        self.entropy_loss_weight = getattr(configs, "entropy_loss_weight", 0.0)
        self._entropy_loss = None  # 当前 step（跨 chunk 聚合后）的熵损失
        self._entropy_vals = []  # 存 (local_loss, N_chunk) 做加权平均
        self.count_entropy = 0
        # ===【新增】专家使用计数（per-step）===
        # expert_topk_counts[j, e]：专家 e 被当作第 j 个 gate 选择的次数
        # expert_total_counts[e]：专家 e 被所有 gate 选中的总次数
        self.register_buffer(
            "expert_topk_counts",
            torch.zeros(self.top_k, self.num_experts, dtype=torch.long)
        )
        self.register_buffer(
            "expert_total_counts",
            torch.zeros(self.num_experts, dtype=torch.long)
        )
        # ===【新增结束】===
        # 【新增】用于 TensorBoard 监控的缓存
        self.last_P_dist = None  # 存储最近一个 step 的 P 分布 [E]
        self.last_f_dist = None  # 存储最近一个 step 的 f 分布 [E]
        # 执行专家权重的正交初始化
        self._init_expert_weights()
        
    @torch.no_grad()
    def reset_usage_counters(self):
        """
        【新增】由外部在“每个 step 结束后 / 下一个 step 开始前”显式调用。
        """
        self.expert_topk_counts.zero_()
        self.expert_total_counts.zero_()

    @torch.no_grad()
    def _init_expert_weights(self):
        """
        仅针对专家层进行初始化，绝不触碰 Gate。
        核心策略：跨专家正交 (Global Orthogonal) 用于 lin1，独立正交用于 lin2。
        """
        # ==========================================
        # 1. 第一层 (lin1): 跨专家全局正交初始化
        # ==========================================
        # 目的：确保 Expert A 和 Expert B 的输入层权重在空间上尽可能垂直(不相关)。
        # 收集所有专家的 lin1 权重 [d_ffn, d_model]
        w1_list = [expert.lin1.weight for expert in self.experts]
        # 拼接成大矩阵 [num_experts * d_ffn, d_model]
        stacked_w1 = torch.cat(w1_list, dim=0)
        # 应用正交初始化
        # gain=sqrt(2) 是因为后面接了 GELU/ReLU 激活函数
        nn.init.orthogonal_(stacked_w1, gain=math.sqrt(2))
        # 切分并赋值回各个专家
        # split_size_or_sections = d_ffn
        chunks = torch.split(stacked_w1, self.configs.d_ffn, dim=0)
        for i, expert in enumerate(self.experts):
            # 赋值权重
            expert.lin1.weight.data.copy_(chunks[i])
            # 偏置归零
            if expert.lin1.bias is not None:
                nn.init.constant_(expert.lin1.bias, 0)
        # ==========================================
        # 2. 其他层: 独立初始化
        # ==========================================
        for expert in self.experts:
            # lin2 (输出层): 独立正交
            # gain=1.0 因为这是线性输出，后面通常没有非线性激活(直接加残差了)
            nn.init.orthogonal_(expert.lin2.weight, gain=1.0)
            if expert.lin2.bias is not None:
                nn.init.constant_(expert.lin2.bias, 0)
            # LayerNorm: 
            # weight -> 1, bias -> 0
            if hasattr(expert.ln, 'weight') and expert.ln.weight is not None:
                nn.init.constant_(expert.ln.weight, 1.0)
            if hasattr(expert.ln, 'bias') and expert.ln.bias is not None:
                nn.init.constant_(expert.ln.bias, 0.0)

    def forward(self, x: torch.Tensor, chunk_id: int, outer_chunksize: int) -> torch.Tensor:
        """
            input : chunk nd d_m
            return : chunk nd d_m
        """
        # --- 步骤 2: (当前前传) ---
        x_flat = rearrange(x, 'chunk nd d_m -> (chunk nd) d_m')  # chunk*n*d d_model == N d_model
        logits = self.gate(x_flat)  # N num_exp
        # ... (Softmax, Top-k, 和归一化) ...
        # 归一化和 Top-k
        logits_softmax = F.softmax(logits, dim=-1)  # N, num_exp
        logits_topk, topk_indices = torch.topk(logits_softmax, self.top_k, dim=-1)  # N, topk, N, topk
        # 重新归一化门控分数
        gate_scores = logits_topk / (logits_topk.sum(dim=-1, keepdim=True) + 1e-6)  # N, topk

        # 每个step显式重置
        if chunk_id == 0:
            self._decorr_vals.clear()
            self._balance_vals.clear()
            self._entropy_vals.clear()  # 【新增】清空熵缓存
            self._entropy_loss = None  # 【新增】清空熵损失
            self._decorr_loss = None
            self._balance_loss = None
        # --- 负载均衡损失计算 (实现加权平均) ---
        last_chunkid = (self.configs.batch_size * self.configs.variables - 1) // outer_chunksize
        collect_balance = self.training and (self.balance_loss_weight > 0.0)
        if collect_balance:
            # 1. 正常计算 local_loss (这部分不变)
            local_loss, P_avg, f_avg = compute_balance_loss(
                logits_softmax,
                topk_indices,
                self.num_experts
            )
            # 2. [新增] 获取当前块的 token 数 N
            N_current_chunk = logits_softmax.size(0)
            # 3. [修改] 缓存 (loss, N) 元组
            self._balance_vals.append((local_loss, N_current_chunk))
            # 4. [修改] 计算“跨 chunk 的加权运行均值”
            # (L1*N1 + L2*N2 + ...) / (N1 + N2 + ...)
            total_n_balance = sum(n for l, n in self._balance_vals)
            if chunk_id == last_chunkid:
                self.last_P_dist = P_avg.detach().cpu()
                self.last_f_dist = f_avg.detach().cpu()
                #assert total_n_balance == self.num_total, "error, decorr loss wrong"
                total_loss_sum_balance = torch.stack(
                    [l * n for l, n in self._balance_vals]
                ).sum()
                self._balance_loss = total_loss_sum_balance / total_n_balance
                self._balance_vals.clear()
                #print("balance loss only compute once in a step")
                self.count_balance += 1
            else:
                self._balance_loss = None  # (或 torch.zeros)
        elif not self.training:
            self._balance_loss = None

        # ---【新增】token 级熵损失计算（同样按 chunk 加权平均）---
        collect_entropy = self.training and (self.entropy_loss_weight > 0.0)
        if collect_entropy:
            # 注意：熵损失的输入要求是“门控最终 logits”，所以这里传 logits
            local_entropy = compute_entropy_loss(logits)  # 【新增】调用工具函数
            N_current_chunk = logits.size(0)
            self._entropy_vals.append((local_entropy, N_current_chunk))

            total_n_entropy = sum(n for l, n in self._entropy_vals)
            if chunk_id == last_chunkid:
                total_entropy_sum = torch.stack(
                    [l * n for l, n in self._entropy_vals]
                ).sum()
                self._entropy_loss = total_entropy_sum / total_n_entropy
                self._entropy_vals.clear()
                self.count_entropy += 1
            else:
                self._entropy_loss = None
        elif not self.training:
            self._entropy_loss = None

        # 分歧损失
        if self.decorr_weight > 0.0 and self.training:
            self.decorr_flag = True
        else:
            self.decorr_flag = False
        sampled_lists = [[] for _ in range(self.top_k)]

        # gpt5的版本，据说更省内存，但速度慢
        N, D = x_flat.shape  # N = (chunk*nd), D = d_model
        k = self.top_k
        y_flat = torch.zeros_like(x_flat)  # 只能有这一张大的“最终输出”
        inner_chunk_size = N  # N 很大了，建议比 512 再大一点，减少 kernel 次数
        for j in range(k):  # k=2
            # 1) 这一步还是要的：把每个 token 当前要去的专家编号排一下
            current_indices = topk_indices[:, j]  # (N,)
            current_scores = gate_scores[:, j]  # (N,)
            # ===【新增】记录第 j 个 gate 的专家使用计数（只在训练态）===
            if self.training:
                with torch.no_grad():
                    # counts_j[e]：当前 chunk 中 expert e 被当作第 j 个选择的次数
                    counts_j = torch.bincount(
                        current_indices,
                        minlength=self.num_experts
                    )
                    self.expert_topk_counts[j] += counts_j
                    self.expert_total_counts += counts_j
            # ===【新增结束】===
            # 2) 只排索引，不动 (N,D) 本体
            sorted_indices, permutation = torch.sort(current_indices)  # 排的是 1D 的 N 个 int，这个还好
            expert_counts = torch.bincount(sorted_indices, minlength=self.num_experts)  # 统计每个整数出现的次数
            expert_boundaries = torch.cumsum(expert_counts, dim=0)
            start = 0
            for i in range(self.num_experts):
                end = expert_boundaries[i].item()
                if end == start:
                    start = end
                    continue
                # 这一步很重要：这是“原始 token 在 x_flat 里的下标”
                token_idx_for_expert = permutation[start:end]  # shape: (n_i,)
                # 3) 分块跑这个专家
                for chunk_start in range(0, token_idx_for_expert.size(0), inner_chunk_size):
                    chunk_end = min(chunk_start + inner_chunk_size, token_idx_for_expert.size(0))
                    ids = token_idx_for_expert[chunk_start:chunk_end]  # 这一小撮 token 的原始位置，ids表示输入token在原始x_flat中的索引
                    # 从原始大输入里“按位置取一撮”
                    expert_input = x_flat.index_select(0, ids)  # (chunk, D)
                    # 跑这个专家
                    expert_output = self.experts[i](expert_input)  # (chunk, D)
                    # -----分歧损失
                    # —— 收集用于 decorrelation 的“小样本”（仅对采样过的 token）——
                    if self.decorr_flag:
                        offset = chunk_id * outer_chunksize * self.configs.num_resolution * self.configs.num_embedding_kernels
                        raw_ids = offset + ids
                        # 取 ids 与 sampled_token_ids 的交集，并保持 ids 的相对顺序
                        # 这样每个 j(第几个专家) 的收集列表 sampled_lists[j] 中都是 [b_sub_j, D]
                        sel_mask = torch.isin(raw_ids, self.sampled_token_ids)  # 与ids大小相同，比如[False,  True, False,  True, False,  True]
                        if sel_mask.any():  # 命中
                            picked_outputs = expert_output[sel_mask]
                            picked_ids = raw_ids[sel_mask]  # <-- 把对应的 ID 也挑出来,这个picked_ids也是x_flat中的索引
                            sampled_lists[j].append((picked_ids, picked_outputs))

                    # 乘 gate
                    gate_chunk = current_scores.index_select(0, ids).unsqueeze(1)
                    expert_output = expert_output * gate_chunk
                    # 写回到 y_flat 的原位
                    y_flat.index_add_(0, ids, expert_output)
                start = end
        # -----分歧损失：本次 MoE.forward 的“局部标量” + 跨 chunk 运行均值
        # —— 训练态汇总 decorrelation 损失（保持梯度）——
        if self.decorr_flag:
            # 用 None 做哨兵：一开始全是空
            k_outputs_by_id = [None] * self.top_k
            for j in range(self.top_k):
                if not sampled_lists[j]:  # 这个 outer-chunk 在第 j 个 gate 上没命中
                    # 按你的不变式：只要有一个 gate 没命中，就当“全部都没有”
                    k_outputs_by_id = [None] * self.top_k
                    break
                # 这个 gate 命中了，正常收集
                all_ids_j = torch.cat([t[0] for t in sampled_lists[j]], dim=0)  # (M_j,)
                all_outputs_j = torch.cat([t[1] for t in sampled_lists[j]], dim=0)  # (M_j, D)
                sorted_indices = torch.argsort(all_ids_j)
                k_outputs_by_id[j] = all_outputs_j[sorted_indices]  # Tensor(M_j, D)
            # ---- 这里不会调用 bool(Tensor)，所以不会炸 ----
            if k_outputs_by_id[0] is not None:
                # 按你的设定，这一刻要么所有都是 Tensor，要么都是 None
                #base_shape = k_outputs_by_id[0].shape
                #for v in k_outputs_by_id[1:]:
                #    assert v.shape == base_shape, "mismatch error"
                # stack: (M_sub, k, d_m)
                experts_out_decorr = torch.stack(k_outputs_by_id, dim=1)
                local_loss, count_chunk = cos2_decorrelation_loss(experts_out_decorr)
                self._decorr_vals.append((local_loss, count_chunk))
            total_n_decorr = sum(n for l, n in self._decorr_vals)
            if total_n_decorr > 0 and (total_n_decorr == self.num_sample or chunk_id == last_chunkid):
                total_loss_sum_decorr = torch.stack(
                    [l * n for l, n in self._decorr_vals]
                ).sum()
                self._decorr_loss = total_loss_sum_decorr / total_n_decorr
                self._decorr_vals.clear()
                #print("decorr loss only compute once in a step")
                self.count_decorr += 1

        # 加上共享专家
        y_flat = y_flat + self.shared_expert(x_flat)
        # 还原形状
        y = rearrange(y_flat, '(b nd) d_m -> b nd d_m', b=x.shape[0], nd=x.shape[1])
        return y


# encoder子层
class Encoder_Layer(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        # --- 两个 Attention ---
        self.self_attn = nn.Sequential(
            SpatialAttention(configs),
            #ChannelAttention(configs)
        )
        # --- 两个 LayerNorm ---
        # 可以试试RMSNorm
        self.norm1 = nn.LayerNorm(configs.d_model)
        self.norm2 = nn.LayerNorm(configs.d_model)
        # --- 残差dropout ---
        self.dropout1 = nn.Dropout(configs.dropout)
        self.dropout2 = nn.Dropout(configs.dropout)
        # --- 专家网络部分 ---
        self.moe = MoE(configs, configs.d_model)

    def forward(self, x, chunk_id: int, outer_chunksize: int):
        """
            input : chunk n*d d_m
            return : chunk n*d d_m
        """
        src = x
        # Pre-LN
        src2 = self.self_attn(self.norm1(src)) # chunk n*d d_m
        src = src + self.dropout1(src2) # chunk n*d d_m
        src2 = self.moe(self.norm2(src), chunk_id=chunk_id, outer_chunksize=outer_chunksize) # chunk n*d d_m
        src = src + self.dropout2(src2) # chunk n*d d_m
        return src


# 输出头
class ReconstructionHead(nn.Module):
    def __init__(self, n: int, d: int):
        super().__init__()
        feature_dim = n * d  # 总的特征维度
        self.projection_head = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=1,  # 目标通道数 (通常是1)
            kernel_size=1,
            bias=True
        )

    def forward(self, x: torch.Tensor, b: int, c: int) -> torch.Tensor:
        """
            input: b c n*d pred_len
            output: b c pred_len
        """
        x = rearrange(x, 'b c nd p_l -> (b c) nd p_l')
        x = self.projection_head(x) # bc 1 pred_len
        output = rearrange(x, '(b c) 1 p_l -> b c 1 p_l', b=b, c=c).squeeze(2)
        return output


# -------------------------------------------------------------------
# ------------------------------ model ------------------------------
# -------------------------------------------------------------------
class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.embedding = Embedding(configs)
        # 输入输出映射
        self.in_projection = nn.Linear(configs.seq_len, configs.d_model)
        self.out_projection = nn.Linear(configs.d_model, configs.pred_len)
        # layers
        self.layers = nn.ModuleList([Encoder_Layer(configs) for _ in range(configs.num_layers)])
        # 输出头
        self.output_head = ReconstructionHead(configs.num_resolution, configs.num_embedding_kernels)
        # RevIn
        self.revin = configs.revin
        if self.revin:
            self.revin_layer = RevIN(configs.variables, affine=configs.affine, subtract_last=configs.subtract_last)
        # --- 添加权重初始化 ---
        #self.apply(self._init_weights)

    # 在 Model 类中添加这个新方法
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear)):
            # Xavier (Glorot) 初始化
            init.xavier_uniform_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, (nn.Conv1d)):
            # Kaiming (He) 初始化
            init.kaiming_uniform_(module.weight, a=math.sqrt(5))  # a=math.sqrt(5) 是 PyTorch 默认值
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm)):
            # LayerNorm 通常初始化为 1 (weight) 和 0 (bias)
            if module.elementwise_affine:
                init.ones_(module.weight)
                init.zeros_(module.bias)

    def forward(self, x: torch.Tensor):
        """
            input: b t c
            output: b pred_len c
        """
        b, t, c = x.shape
        # Normalization
        if self.revin:
            x = self.revin_layer(x, 'norm') # b t c
        # 把 c 合并进 batch： (b*c) t
        x = x.permute(0, 2, 1).contiguous().view(b * c, t)  # (bc) t
        bc = b * c
        nd = self.configs.num_resolution * self.configs.num_embedding_kernels
        dm = self.configs.d_model
        pred_len = self.configs.pred_len
        # --- 通道微批，控制峰值显存 ---
        outer_chunk = bc
        chunk_id = 0
        outs = []
        for start in range(0, bc, outer_chunk):
            end = min(start + outer_chunk, bc)
            z = x[start:end]  # (chunk) t
            z = self.embedding(z)  # (chunk) (n*d) t
            z = self.in_projection(z)  # (chunk) (n*d) d_m
            # encoder layers
            for layer in self.layers:
                # checkpoint 仍然可用；合并后 kernel 更大更高效
                """z = checkpoint(
                    layer,
                    z,
                    chunk_id=chunk_id,
                    outer_chunksize=outer_chunk,
                    use_reentrant=False
                )"""
                #z = checkpoint(layer, z, chunk_id, outer_chunk, use_reentrant=False)
                z = layer(z, chunk_id=chunk_id, outer_chunksize=outer_chunk)
            # 映射到 pred_len
            z = self.out_projection(z)  # (chunk) (n*d) pred_len
            outs.append(z)
            chunk_id += 1
        x = torch.cat(outs, dim=0)  # (bc) (n*d) pred_len
        # 输出头
        x = x.view(b, c, nd, pred_len)  # b c (n*d) pred_len
        x = self.output_head(x, b=b, c=c)  # b c pred_len
        out = x.permute(0, 2, 1).contiguous()  # b pred_len c
        # DeNormalization
        if self.revin:
            out = self.revin_layer(out, 'denorm')
        return out


