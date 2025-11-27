import pandas as pd
import numpy as np  # <<< 新增：用于随机子集
from torch.utils.data import Dataset, DataLoader
# -------------------- DDP 新增 --------------------
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
# -------------------- DDP 结束 --------------------
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')


class MyDataset(Dataset):
    def __init__(
        self,
        dataset=None,
        flag='train',
        size=None,
        path=None,
        scale=True,
        timeenc=1,
        freq='h',
        subset_ratio=1.0  # <<< 新增：子集比例（只对 train 生效）
    ):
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

        self.subset_ratio = subset_ratio  # <<< 保存子集比例
        self.indices = None               # <<< 训练集子集使用的索引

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
            # 注意：用 train 区间的统计量标准化全体数据，避免信息泄露
            data = self.scaler.transform(df_data.values)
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
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
        else:
            data_stamp = None

        # 有的数据集可能需要数据增强
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        # ----------------- 新增：训练集随机子集 -----------------
        # 只对 train 集 (set_type == 0) 且 subset_ratio < 1.0 时生效
        total_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        if self.set_type == 0 and self.subset_ratio < 1.0 and total_len > 0:
            keep_len = max(1, int(total_len * self.subset_ratio))
            # 随机选择窗口起点
            idx = np.random.choice(total_len, keep_len, replace=False)
            self.indices = np.sort(idx)  # 排序保证 index 单调
        else:
            self.indices = None
        # ------------------------------------------------------

    def __getitem__(self, index):
        # 如果有子集索引，先映射
        if self.indices is not None:
            index = self.indices[index]

        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        total_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        if self.indices is None:
            return total_len
        else:
            return len(self.indices)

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
    else:  # train
        shuffle_flag = True
        drop_last = True
        batch_size = cfg.batch_size
        freq = cfg.freq

    # -------- 新增：训练集随机 60%，其他集 100% --------
    if flag == 'train':
        subset_ratio = 0.6   # 训练集随机保留 60%
    else:
        subset_ratio = 1.0   # val / test 用全量
    # ------------------------------------------------

    data_set = MyDataset(
        dataset=cfg.dataset,
        path=root / "dataset" / cfg.path,
        flag=flag,
        size=[cfg.seq_len, cfg.pred_len],
        freq=freq,
        timeenc=timeenc,
        subset_ratio=subset_ratio  # <<< 新增参数
    )

    # DDP 更改 
    sampler = None
    # 检查 DDP 是否已初始化
    is_ddp = dist.is_available() and dist.is_initialized()
    # DDP 仅在 'train' 和 'val' 模式下使用 Sampler，'test' 模式假定总是在 rank 0 上单独运行，不需要 Sampler
    if is_ddp and flag != 'test':
        sampler = DistributedSampler(
            data_set,
            num_replicas=dist.get_world_size(),  # 所有进程数
            rank=dist.get_rank(),                # 全局 rank
            shuffle=shuffle_flag                 # Sampler 内部会处理 shuffle
        )
        # 使用 Sampler 时 DataLoader 的 shuffle 必须为 False
        shuffle_flag = False

    # 仅在主进程上打印
    if not is_ddp or dist.get_rank() == 0:
        print(f'Stage:{flag} | length of {flag}_data: {len(data_set)}')

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,   # DDP 时为 False, 单卡时根据 flag
        sampler=sampler,        # DDP 时为 Sampler, 单卡时为 None
        num_workers=cfg.num_workers,
        drop_last=drop_last,
        pin_memory=True,
        persistent_workers=True
    )
    return data_set, data_loader
