import argparse

def build_parser():
    p = argparse.ArgumentParser(description='own_model')

    # ---------- basic ----------
    # seed
    p.add_argument('--seed', type=int, default=1993)
    # device注意：bool 参数不要用 type=bool，改用 action
    p.add_argument('--use_gpu', action='store_false', default=True)
    p.add_argument('--use_multi_gpu', action='store_true', default=False)
    p.add_argument('--devices', type=str, default='0,1,2,3')
    # training
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--learning_rate', type=float, default=2.871434161099468e-04)
    p.add_argument('--lr_scheduler', type=str, default='5')
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--embed', type=str, default='timeF')
    p.add_argument('--amp', action='store_true', default=False)
    p.add_argument('--weight_decay', type=float, default=2.8218331949260126e-04)
    p.add_argument('--accumulate_step', type=int, default=2) # 累计梯度
    # data sample mainly for optuna
    p.add_argument('--jitter_std', type=float, default=0.0) # 噪声数据增强
    p.add_argument('--train_window_step', type=int, default=8, help='训练集滑窗起点步长，每隔 N 个时间步取一个窗口')

    # ---------- model ----------
    p.add_argument('--name', type=str, default="own")
    p.add_argument('--num_resolution', type=int, default=3) # n
    p.add_argument('--num_embedding_kernels', type=int, default=28) # d
    p.add_argument('--d_model', type=int, default=64)
    p.add_argument('--num_layers', type=int, default=6) # transformer 层数
    p.add_argument('--len_patch', type=int, default=12) # 空间注意力patch大小
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--num_heads', type=int, default=4)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--num_experts', type=int, default=6)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--d_ffn', type=int, default=256) # 专家卷积的中间维度
    p.add_argument('--num_rbf_neurons', type=int, default=32)
    p.add_argument('--use_time_features', action='store_true', default=False)
    # -----decorrelation loss
    p.add_argument('--decorr_sample_ratio', type=float, default=1.0) # 采样率
    p.add_argument('--decorr_max_samples', type=int, default=102400000)
    p.add_argument('--decorr_weight', type=float, default=50.0) # 分歧损失权重
    # -----balance loss
    p.add_argument('--balance_loss_weight', type=float, default=0.01)  # （E=完全尖锐，1=最均匀,全局有效专家数是 E/Lbalance)
    # -----entorpy loss
    p.add_argument('--entropy_loss_weight', type=float, default=0.005)  # （0=完全尖锐，1=最均匀,per-token有效专家数是E(entropy_loss)次幂）
    # -----RBF门控监控
    p.add_argument('--rbf_debug', action='store_true', help='Enable RBF debugging') # RBF 可视化调试开关
    p.add_argument('--rbf_debug_max_tokens', type=int, default=2048)
    # RevIN
    p.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    p.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    p.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    # position embedding
    p.add_argument('--embedding_mode', type=str, default='sin_cos',
                   help="['gauss == normal','zeros','zero','uniform','lin1d','exp1d','lin2d','exp2d','sin_cos', None]")
    p.add_argument('--learnable', action='store_true', default=False)

    # ---------- dataset ----------
    p.add_argument('--dataset', type=str, default="ETTh1")
    p.add_argument('--path', type=str, default="ETTh1.csv")
    p.add_argument('--variables', type=int, default=7)
    p.add_argument('--freq', type=str, default='h', help='temporal sample frequency options: '
                                                         '[s:secondly, t:minutely, h:hourly, d:daily, '
                                                         'b:business days, w:weekly, m:monthly]')
    return p

def parse_args():
    return build_parser().parse_args()
