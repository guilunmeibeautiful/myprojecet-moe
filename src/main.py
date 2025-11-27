from pathlib import Path
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from src.data_loader import data_provider
from src.own import Model
from src.train import train_and_evaluate
from src.test import test
from src.cli import parse_args
import time
from utils.tools import setup_devices, setup_logging, setup_environment, \
    setup_criterion, setup_optimizer, setup_checkpoints, print_model_parameters


def main():
    # root = Path(__file__).resolve().parent.parent
    # configurations
    cfg = parse_args()
    # -------------------- DDP 更改 (初始化) --------------------
    # 1. DDP 初始化: torchrun 会自动设置 'LOCAL_RANK' 环境变量
    # 假设有2个服务器，每个服务器有四个gpu，那么：
    """
        服务器 1（Node 0）：
        进程 0: local_rank=0, global_rank=0 (主进程)
        进程 1: local_rank=1, global_rank=1
        进程 2: local_rank=2, global_rank=2
        进程 3: local_rank=3, global_rank=3
        服务器 2（Node 1）：
        进程 4: local_rank=0, global_rank=4
        进程 5: local_rank=1, global_rank=5
        进程 6: local_rank=2, global_rank=6
        进程 7: local_rank=3, global_rank=7
    """
    dist.init_process_group(backend="nccl")
    # local_rank 对应当前进程在*某个服务器机器*上的 GPU 编号 (0, 1, 2, 3)
    local_rank = int(os.environ['LOCAL_RANK'])
    # global_rank 对应当前进程在*所有机器*中的全局唯一编号
    global_rank = dist.get_rank()
    # device 设置为 local_rank 对应的 GPU
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    # -----logging
    # 只让 0 号进程执行日志记录，避免 4 个进程同时写入
    if global_rank == 0:
        setup_logging(cfg)
    # -----environment
    setup_environment(cfg.seed)
    # -----允许 PyTorch 使用 TF32 来加速 matmul，提升速度，medium更激进，默认的highest最慢但精度略高
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    # -----固定尺寸提升速度
    torch.backends.cudnn.benchmark = True
    # -----强制使用flash attention
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    # -----checkpoints
    checkpoints_path = setup_checkpoints()
    # -----criterion
    criterion = setup_criterion()
    # -----device
    #device, gpu_ids = setup_devices(cfg)
    #device = torch.device('cuda:0')
    # -----data
    if global_rank == 0:
        print('*' * 50)
    # 返回带 Sampler 的 DDP loader
    train_data, train_loader = data_provider(cfg, flag='train')
    valid_data, valid_loader = data_provider(cfg, flag='val')
    test_for_val_data, test_for_val_loader = data_provider(cfg, flag='test_for_val')
    #你本地这个 VSCode 终端会接收 所有 rank 的 Python 进程的标准输出，这些进程各自绑定了不同的 GPU。
    if global_rank == 0:
        print('*' * 50)
    # -----model
    #model = torch.compile(Model(cfg).float().to(device))
    model = Model(cfg).float().to(device)
    # 3. 用 DDP 包装模型
    # find_unused_parameters=False 速度更快，如果你的模型没有“挂空挡”的参数,moe天生有，所以置为True
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) 
    # -----params count
    # 只在主进程打印
    if global_rank == 0:
        # 必须打印 model.module 的参数，而不是 DDP 包装器。因为此时有DDP包装，所以model.module相当于model
        print_model_parameters(model.module)
    # -----optimizer
    optimizer = setup_optimizer(cfg, model)
    if global_rank == 0:
        print("amp:", cfg.amp)
    # -----train
    train_and_evaluate(cfg=cfg, device=device, model=model, train_loader=train_loader,
                      valid_loader=valid_loader, test_for_val_loader=test_for_val_loader, criterion=criterion,
                      optimizer=optimizer, checkpoints_path=checkpoints_path)
    # 1. 等待所有进程训练完毕,让所有进程在此处等待，直到所有进程都执行到barrier位置才继续
    dist.barrier()
    # 2. 只有主进程 (rank 0) 负责加载最佳模型并执行*最终*测试
    if global_rank == 0:
        #print("Training finished. Starting final test on rank 0...")
        # 3. 在 rank 0 上创建*普通*的(非DDP) test loader
        # (我们对 data_loader.py 的修改会确保 flag='test' 时不使用 DDP Sampler)
        test_data, test_loader = data_provider(cfg, flag='test')
        # 4. 加载最佳模型
        p = Path(checkpoints_path)
        # 创建一个*新*的、*非 DDP* 的模型来加载权重
        model_for_test = Model(cfg).float().to(device)
        # 加载由 DDP (model.module) 保存的 state_dict
        model_for_test.load_state_dict(torch.load(p / f'{cfg.name}' / 'best_model.pth'))
        # -----test
        test(cfg=cfg, device=device, model=model_for_test, test_data=test_data, test_loader=test_loader)
    # 4. 清理 DDP 进程组,清理分布式训练环境，释放资源。
    dist.destroy_process_group()

if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    rank = int(os.environ.get("RANK", 0))  # 单卡/非DDP时默认0
    if rank == 0:
        print(f"Total time: {end_time - start_time:.4f}s")