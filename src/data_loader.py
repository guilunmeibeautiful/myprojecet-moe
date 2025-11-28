import pandas as pd
from torch.utils.data import Dataset, DataLoader
# -------------------- DDP 新增 --------------------
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
# -------------------- DDP 结束 --------------------
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings
from pathlib import Path
import numpy as np  # <<< 新增：用于 jitter 噪声

warnings.filterwarnings('ignore')


class MyDataset(Dataset):
    def __init__(self, dataset=None, flag='train', size=None, path=None, scale=True, timeenc=1, freq='h', jitter_std=0.0, step: int = 1):
        self.dataset = dataset
        assert len(size) == 2, "size[seq_len, pred_len]"
        self.seq_len = size[0]
        self.pred_len = size[1]
        assert flag in ['train', 'test', 'val', 'test_for_val']
        type_map = {'train': 0, 'val': 1, 'test': 2, 'test_for_val': 3}
        self.set_type = type_map[flag]
        self.timeenc = timeenc
        self.scale = scale
        self.freq = freq
        self.path = path
        self.jitter_std = jitter_std  # <<< 新增：保存 jitter 强度
        self.step = int(step) # 采样步长跨度
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(self.path)
        cols_data = df_raw.columns[1:]
        df_data = df_raw[cols_data]
        # 检测数据集
        filename = self.dataset.lower()
        if 'etth' in filename:
            points_per_day = 24
            train_end = 12 * 30 * points_per_day  # 12个月
            val_end = train_end + 4 * 30 * points_per_day  # 再加4个月
            test_end = val_end + 4 * 30 * points_per_day  # 再加4个月
        elif 'ettm' in filename:
            self.freq = 't'
            points_per_day = 24 * 4  # 15分钟间隔
            train_end = 12 * 30 * points_per_day
            val_end = train_end + 4 * 30 * points_per_day
            test_end = val_end + 4 * 30 * points_per_day
        else:
            # 不同数据集的freq可能不一样，这里不做区别，可以做
            num_train = int(len(df_raw) * 0.7)
            num_test = int(len(df_raw) * 0.2)
            num_vali = len(df_raw) - num_train - num_test
            train_end = num_train
            val_end = num_train + num_vali
            test_end = num_train + num_vali + num_test
        border1s = [0, train_end - self.seq_len, val_end - self.seq_len, val_end - self.seq_len]
        border2s = [train_end, val_end, test_end, test_end]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        # scale
        if self.scale:
            train_data = df_data[border1s[0]: border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)  # 训练数据的特征取标准化全体数据，防止信息泄露
        else:
            data = df_data.values
        # data_stamp
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
        else:
            data_stamp = None
        # 有的数据集可能需要数据增强
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
        
    def __getitem__(self, index):
        # <<< 修改：index 先映射到逻辑窗口索引，再乘 step 得到真正起点
        #s_begin = index
        s_begin = index * self.step 
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end].copy()
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        
        # <<< 新增：只对训练集加一点 jitter 噪声
        if self.set_type == 0 and self.jitter_std > 0.0:
            noise = np.random.normal(loc=0.0, scale=self.jitter_std, size=seq_x.shape)
            seq_x = seq_x + noise

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        #return len(self.data_x) - self.seq_len - self.pred_len + 1
        # <<< 修改：考虑 step 后的有效窗口数
        total_len = len(self.data_x)
        max_start = total_len - self.seq_len - self.pred_len + 1
        if max_start <= 0:
            return 0
        # 起点序列：0, step, 2*step, ... <= max_start-1
        # 个数 = ceil(max_start / step)
        return (max_start + self.step - 1) // self.step  # <<< 修改

    def inverse_transform(self, data):
        """可以在预测的时候回归原尺度，
        如果只是为了判断mse和mae等，也可以不回归原尺度。
        注意，预测和真实应该同时回归原尺度或不回归"""
        return self.scaler.inverse_transform(data)


def data_provider(cfg, flag):
    timeenc = 0 if cfg.embed != 'timeF' else 1
    root = Path(__file__).resolve().parent.parent

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = cfg.freq
    elif flag in ['test_for_val', 'val']:
        shuffle_flag = False
        drop_last = False
        batch_size = cfg.batch_size
        freq = cfg.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = cfg.batch_size
        freq = cfg.freq
        
    # <<< 新增：设置滑窗步长（只对 train 用步长，其它保持原来 dense）
    if flag == 'train':
        jitter_std = getattr(cfg, 'jitter_std', 0.0) # 没配的话不加噪声
    else:
        jitter_std = 0.0
    # <<< 新增：设置滑窗步长（只对 train 稀疏采样，其它保持 dense）
    if flag == 'train':
        window_step = int(getattr(cfg, 'train_window_step', 1))  # 命令行控制 N
    else:
        window_step = 1

    data_set = MyDataset(
        dataset=cfg.dataset,
        path=root / "dataset" / cfg.path,
        flag=flag,
        size=[cfg.seq_len, cfg.pred_len],
        freq=freq,
        timeenc=timeenc,
        jitter_std=jitter_std, # <<< 新增：传入 jitter 强度
        step=window_step, 
    )

    # DDP 更改 
    sampler = None
    # 检查 DDP 是否已初始化
    is_ddp = dist.is_available() and dist.is_initialized()
    # DDP 仅在 'train' 和 'val' 模式下使用 Sampler，'test' 模式假定总是在 rank 0 上单独运行，不需要 Sampler
    if is_ddp and flag != 'test':
        sampler = DistributedSampler(
            data_set,
            num_replicas=dist.get_world_size(), # 所有机器上的总进程数
            rank=dist.get_rank(), # 这是全局rank，global_rank,返回一个数字，进程0返回0，进程1返回1这样
            shuffle=shuffle_flag  # Sampler 内部会处理 shuffle
        )
        # 多卡的时候，设置为false。当使用 Sampler 时，DataLoader 的 shuffle 必须为 False
        shuffle_flag = False
    # 仅在主进程上打印，全局进程号为0的进程
    if not is_ddp or dist.get_rank() == 0:
        print(f'Stage:{flag} | length of {flag}_data: {len(data_set)}')

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,       # DDP 时为 False, 单卡时为 True/False
        sampler=sampler,            # DDP 时为 Sampler, 单卡时为 None
        num_workers=cfg.num_workers,
        drop_last=drop_last,
        pin_memory=True,            # 减少cpu和gpu通信开销
        persistent_workers=True     # wokers一直存在，缓解epoch间的卡顿
    )
    return data_set, data_loader




