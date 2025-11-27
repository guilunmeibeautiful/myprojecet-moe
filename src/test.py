import torch
import os
import time
import numpy as np
import logging
from tqdm import tqdm
from torch.amp import autocast, GradScaler
#from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from utils.tools import setup_tqdm
from utils.metrics import metric
from pathlib import Path


def test(cfg, device, model, test_data, test_loader):
    model.eval()
    # tqdm
    bar_format = setup_tqdm()

    predictions = []
    ground_truths = []
    observations = []
    test_start = time.time()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc=f"Testing", unit="sample",
                                       bar_format=bar_format, ascii=" ░▒█", ncols=80)):
            batch_x, batch_y, batch_x_mark, batch_y_mark = (data.float().to(device) for data in batch)

            # forward propagation
            #with autocast(enabled=cfg.amp):
            outputs = model(batch_x)

            """obs, gt, pred = [test_data.inverse_transform(data.squeeze(0).detach().cpu().numpy())
                             for data in [batch_x, batch_y, outputs]]"""

            obs, gt, pred = [data.cpu().numpy() for data in [batch_x, batch_y, outputs]]

            observations.append(np.expand_dims(obs, 0))
            predictions.append(np.expand_dims(pred, 0))
            ground_truths.append(np.expand_dims(gt, 0))

    test_time = time.time() - test_start

    observations = np.concatenate(observations, axis=0)
    predictions = np.concatenate(predictions, axis=0)
    ground_truths = np.concatenate(ground_truths, axis=0)

    mae, mse, rmse, mape, mspe = metric(predictions, ground_truths)

    result = (
        f"Test Results:\n"
        f"MSE: {mse:.5f} | MAE: {mae:.5f}\n"
        f"RMSE: {rmse:.4f} | MAPE: {mape:.4f}% | MSPE: {mspe:.4f}%\n"
        f"test time: {test_time}\n"
    )
    print(result)
    logging.info(result)


