import torch
import torch.distributed as dist
from utils.tools import EarlyStopping, setup_scheduler, setup_tqdm, reset_moe_usage_counters, collect_moe_usage_stats
import time
import logging
from tqdm import tqdm
from torch.amp import autocast, GradScaler
#from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from analysis.rbf_gate_analysis import log_rbf_gate_stats_for_model  # <<< 新增：PCA 可视化工具
from src.my_tensorboard import setup_tensorboard, log_moe_usage_to_tensorboard
from utils.tools import count_module_parameters, EpochLogger, sum_decorr_losses, sum_balance_losses, assert_moe, Colors, sum_entropy_losses


def train_and_evaluate(cfg, device, model, train_loader, valid_loader,
                       test_for_val_loader, criterion, optimizer, checkpoints_path):
    # -----获取 rank
    is_ddp = dist.is_available() and dist.is_initialized()
    global_rank = dist.get_rank() if is_ddp else 0
    # -----total parameters
    if global_rank == 0:
        # 必须传入 model.module 来计算正确的参数 (DDP 包装器有额外参数)
        total_params = count_module_parameters(model.module if is_ddp else model) # 因为此时有DDP包装，所以model.module相当于model
        logging.info(f"Total parameters: {total_params}")
        print(f"Total parameters: {total_params}")
    # -----tqdm
    bar_format = setup_tqdm()
    # -----early stop
    early_stopping = EarlyStopping(patience=cfg.patience)
    # -----checkpoints
    checkpoints_path = Path(checkpoints_path)
    # -----scheduler
    scheduler = setup_scheduler(cfg, optimizer, train_loader)
    # -----GradScaler for AMP
    # 根据你的训练总步数调整：
    #total_training_steps = len(train_loader) * cfg.epochs
    #growth_interval = max(100, total_training_steps // 50) 
    #scaler = GradScaler(enabled=cfg.amp, growth_interval=growth_interval)
    scaler = GradScaler(enabled=cfg.amp)
    # -----Epoch Logger
    epoch_logger = EpochLogger()
    # -----TensorBoard
    # DDP环境只记录rank0
    writer = None
    if global_rank == 0:
        writer = setup_tensorboard(cfg) 
    #writer = setup_tensorboard(cfg)
    # -----accumulate_step
    accumulate_step = getattr(cfg, 'accumulate_step', 1)
    # -----跟踪最后一个 batch 的索引
    last_batch_index = len(train_loader) - 1

    # -------------------- Training stage --------------------
    best_val_loss = float('inf')
    for epoch in range(cfg.epochs):
        # 必须在每个 epoch 开始时调用，以确保 DDP 正确打乱数据
        if is_ddp and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        train_loss = torch.tensor(0.0, device=device)
        train_aux_decorr = torch.tensor(0.0, device=device)
        train_aux_balance = torch.tensor(0.0, device=device)
        train_aux_entropy = torch.tensor(0.0, device=device)
        train_start = time.time()
        # 配合梯度累积
        optimizer.zero_grad()
        
        # 只在 rank 0 上显示进度条
        train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{cfg.epochs}",
                          unit="batch", bar_format=bar_format, ascii=" ░▒█", ncols=80,
                          disable=(global_rank != 0)) # 关键
        for i, batch in enumerate(train_pbar):
            # 这里是一个 step 的开始：先把 MoE usage 清零
            reset_moe_usage_counters(model.module if is_ddp else model)
            #optimizer.zero_grad()
            # unpack data
            batch_x, batch_y, batch_x_mark, batch_y_mark = (data.float().to(device) for data in batch)
            # forward propagation
            with autocast(device_type="cuda", enabled=cfg.amp, dtype=torch.bfloat16): # 使用BF16
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss_for_logging = loss.detach().clone()
                # 在所有 4 个 GPU 间求平均
                if is_ddp:
                    """
                        loss_for_logging：需要同步的损失张量
                        op=dist.ReduceOp.AVG：操作类型，计算所有进程的平均值
                        这么做完全是为了记录训练损失log，不是为了计算梯度(注意)
                        在 DDP 里，每个 rank 都用自己的 mini-batch 计算 loss 并 backward()，
                        DDP 内部会对梯度做 all_reduce(AVG)，所以你不用提前对 loss 做全局平均。
                        辅助损失 aux_decorr / aux_balance 跟主 loss 是一样的
                    """
                    # 改op会在所有gpu上原地操作，所以要detach断开计算图，还要clone（因为detach与原张量共享内存）
                    dist.all_reduce(loss_for_logging, op=dist.ReduceOp.AVG) 
                # 累加 *平均后* 的 loss
                train_loss = train_loss + loss_for_logging.item()
            # 分歧损失
            aux_decorr = sum_decorr_losses(model.module if is_ddp else model)
            if aux_decorr is not None and cfg.decorr_weight > 0:
                loss = loss + 0.0 * aux_decorr # cfg.decorr_weight
                aux_decorr_loss_for_logging = aux_decorr.detach().clone()
                if is_ddp:
                    dist.all_reduce(aux_decorr_loss_for_logging, op=dist.ReduceOp.AVG) 
                train_aux_decorr = train_aux_decorr + aux_decorr_loss_for_logging.item()
            # 负载均衡损失
            aux_balance = sum_balance_losses(model.module if is_ddp else model)
            if aux_balance is not None and cfg.balance_loss_weight > 0:
                loss = loss + cfg.balance_loss_weight * aux_balance # cfg.balance_loss_weight
                aux_balance_loss_for_logging = aux_balance.detach().clone()
                if is_ddp:
                    dist.all_reduce(aux_balance_loss_for_logging, op=dist.ReduceOp.AVG) 
                train_aux_balance = train_aux_balance + aux_balance_loss_for_logging.item()
            # entropy损失
            aux_entropy = sum_entropy_losses(model.module if is_ddp else model)
            if aux_entropy is not None and cfg.entropy_loss_weight > 0:
                #entropy_loss_weight = 0.0 if epoch<5 else cfg.entropy_loss_weight
                loss = loss + 0.0 * aux_entropy # cfg.entropy_loss_weight
                aux_entropy_loss_for_logging = aux_entropy.detach().clone()
                if is_ddp:
                    dist.all_reduce(aux_entropy_loss_for_logging, op=dist.ReduceOp.AVG)
                train_aux_entropy = train_aux_entropy + aux_entropy_loss_for_logging.item()
            # assert_moe(model, cfg)
            #assert_moe(model.module if is_ddp else model, cfg)
            # Lasso & Ridge
            """l1_lambda = 0.00001
            l1_penalty = 0
            l2_lambda = 0.0001
            l2_penalty = 0
            for name, param in model.named_parameters(): # 通常只对权重应用正则化，跳过偏置项
                if param.requires_grad and 'bias' not in name:
                    l1_penalty += torch.sum(torch.abs(param))
                    l2_penalty += torch.sum(param.pow(2))
            loss = loss + (l2_lambda * l2_penalty)# 只加了L2"""
            loss = loss / accumulate_step
            scaler.scale(loss).backward()  # 反向传播
            if (i+1) % accumulate_step == 0 or (i == last_batch_index):
                # backward & optimization
                # --- 梯度剪裁开始 ---
                # 1. 在剪裁前，必须先 unscale 梯度
                #scaler.unscale_(optimizer)
                # 2. 对 unscale 后的梯度进行剪裁
                # (max_norm=1.0 是一个常见的起始值)
                #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.7725) 
                # --- 梯度剪裁结束 ---
                scaler.step(optimizer) # 参数更新
                scaler.update() # 更新缩放因子
                optimizer.zero_grad() # 清空梯度
                # batch scheduler
                if cfg.lr_scheduler in {'4', '5', '6'}:
                    scheduler.step()
                # 统计 usage，只在最后一个 step 的时候记录
                if i == len(train_loader) - 1:
                    usage_stats = collect_moe_usage_stats(model.module if is_ddp else model, total_num_layers=cfg.num_layers)
                    # 【新增】写入 TensorBoard（只在 rank0）
                    if (writer is not None) and (global_rank == 0):
                        log_moe_usage_to_tensorboard(writer, usage_stats, epoch)
                        # ===【新增：RBF Gate 统计 & PCA 可视化】===
                        # 这里用 0-based epoch，每 5 个 epoch 记录一次，例如 0,5,10,15,...
                        if epoch % 5 == 0:
                            # 导入刚才写的函数
                            from utils.tools import log_moe_distribution_stats 
                            
                            # 指定你关心的层，比如第 3 层 (index 2) 和最后一层 (index 5)
                            target_layers_to_watch = [3, cfg.num_layers - 1]
                            
                            log_moe_distribution_stats(
                                writer=writer, 
                                model=(model.module if is_ddp else model), 
                                epoch=epoch,
                                target_layers=target_layers_to_watch
                            )
                            log_rbf_gate_stats_for_model(
                                writer=writer,
                                model=(model.module if is_ddp else model),
                                epoch=epoch,
                                total_num_layers=cfg.num_layers,
                                save_root=Path("analysis") / "rbf_pca"
                            )
                        # ===【新增结束】===

        train_time = time.time() - train_start

        # -------------------- validation stage --------------------
        model.eval()
        valid_loss = torch.tensor(0.0, device=device)
        test_for_val_loss = torch.tensor(0.0, device=device)
        valid_start = time.time()
        valid_pbar = tqdm(valid_loader, desc=f"Validating Epoch {epoch + 1}/{cfg.epochs}",
                          unit="batch", bar_format=bar_format, ascii=" ░▒█", ncols=80,
                          disable=(global_rank != 0)) # 关键
        with torch.no_grad():
            for i, batch in enumerate(valid_pbar):
                batch_x, batch_y, batch_x_mark, batch_y_mark = (data.float().to(device) for data in batch)
                # forward
                #with autocast(device_type="cuda", enabled=cfg.amp):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                # 在 no_grad() 下, loss 自动 detach
                if is_ddp:
                    dist.all_reduce(loss, op=dist.ReduceOp.AVG)
                valid_loss = valid_loss + loss.item()
            valid_time = time.time() - valid_start
        test_for_val_pbar = tqdm(test_for_val_loader, desc=f"test_for_val Epoch {epoch + 1}/{cfg.epochs}",
                          unit="batch", bar_format=bar_format, ascii=" ░▒█", ncols=80,
                          disable=(global_rank != 0)) # 关键
        with torch.no_grad():
            for i, batch in enumerate(test_for_val_pbar):
                batch_x, batch_y, batch_x_mark, batch_y_mark = (data.float().to(device) for data in batch)
                # forward
                #with autocast(device_type="cuda", enabled=cfg.amp):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                # 在 no_grad() 下, loss 自动 detach
                if is_ddp:
                    dist.all_reduce(loss, op=dist.ReduceOp.AVG)
                test_for_val_loss = test_for_val_loss + loss.item()
            test_for_val_time = time.time() - valid_start - valid_time

        # -------------------- epoch_logger --------------------
        avg_train_loss = train_loss / len(train_loader)
        train_aux_decorr = (train_aux_decorr / len(train_loader)) 
        train_aux_balance = (train_aux_balance / len(train_loader))
        train_aux_entropy = (train_aux_entropy / len(train_loader))
        avg_valid_loss = valid_loss / len(valid_loader)
        avg_test_for_val_loss = test_for_val_loss / len(test_for_val_loader)
        # 只有Rank0号主进程写日志
        if global_rank == 0:
            epoch_logger.log_epoch(train_time, valid_time, test_for_val_time, avg_train_loss, avg_valid_loss, avg_test_for_val_loss, epoch)
            print(
                  f"train_aux_decorr: {train_aux_decorr:.5f} | "
                  f"train_aux_balance: {train_aux_balance:.5f} | "
                  f"train_aux_entropy: {train_aux_entropy:.5f} | "
                  f"{Colors.GREEN}Train: {avg_train_loss:.5f}{Colors.RESET} | " 
                  f"{Colors.BLUE}Valid: {avg_valid_loss:.5f}{Colors.RESET} | "
                  f"{Colors.YELLOW}test_for_val: {avg_test_for_val_loss:.5f}{Colors.RESET} | "
                  )
            # -------------------- tensorboard损失多曲线 --------------------
            if writer is not None:
                writer.add_scalars(
                    "loss/main",  # 这个 tag 下是一张图
                    {
                        "train": avg_train_loss,
                        "val": avg_valid_loss,
                        "test_for_val": avg_test_for_val_loss,
                    },
                    epoch
                )
                # （可选）辅助损失也可以类似分组
                writer.add_scalars(
                    "loss/aux",
                    {
                        "decorr": train_aux_decorr,
                        "balance": train_aux_balance,
                        "entropy": train_aux_entropy,
                    },
                    epoch
                )

        # -------------------- best model save --------------------
        if global_rank == 0:
            if not (checkpoints_path / f'{cfg.name}').exists():
                (checkpoints_path / f'{cfg.name}').mkdir(parents=True, exist_ok=True)
            
            if avg_valid_loss < best_val_loss:
                best_val_loss = avg_valid_loss
                improved_valid_loss = f"New best model saved with val_loss: {best_val_loss:.5f}"
                logging.info(improved_valid_loss)
                # 关键：必须保存 model.module 的 state_dict
                torch.save(
                    (model.module if is_ddp else model).state_dict(), 
                    checkpoints_path / f'{cfg.name}' / 'best_model.pth'
                )

        # -------------------- early stop --------------------
        # DDP 同步 Early Stop 
        early_stopping(avg_valid_loss) # 所有进程都计算
        # Rank 0 决定是否停止
        stop_signal = torch.tensor(1.0 if early_stopping.early_stop else 0.0, device=device)
        # Rank 0 将决定广播给所有其他进程
        if is_ddp:
            dist.broadcast(stop_signal, src=0)
        # 所有进程检查信号
        if stop_signal.item() == 1.0:
            if global_rank == 0:
                print("Early stopping triggered!")
                logging.info("Early stopping triggered!")
            break # 所有进程一起 break 循环

        # epoch scheduler
        if cfg.lr_scheduler in {'0', '1', '2'}:
            scheduler.step()
        elif cfg.lr_scheduler == '3':
            scheduler.step(avg_valid_loss)

    # close tensorboard
    if writer is not None and global_rank == 0:
        writer.close()