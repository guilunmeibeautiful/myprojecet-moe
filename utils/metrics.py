import numpy as np


def MAE(pred, true):
    # MAE 衡量的是预测值与真实值之间的平均绝对差异。它对每个数据点的误差大小赋予相同的权重，即不考虑误差的平方或百分比。
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    # MSE 衡量的是预测值与真实值之间的平方差的平均值。由于是平方误差，它对较大的误差更加敏感，通常用来惩罚离群值。
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    # RMSE 是 MSE 的平方根，意味着它恢复了原始数据的单位，使得其与数据的实际值相同。RMSE 对离群值非常敏感。
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true, eps=1e-8):
    # MAPE 衡量的是预测误差的相对误差，即每个数据点的绝对误差占真实值的百分比的平均值。
    return np.mean(np.abs((pred - true) / (true + eps)))


def MSPE(pred, true, eps=1e-8):
    # MSPE 是 MAPE 的平方形式，衡量的是每个数据点相对误差的平方的平均值。它与 MAPE 类似，但对大的相对误差给予更大的惩罚。
    return np.mean(np.square((pred - true) / (true + eps)))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    return mae, mse, rmse, mape, mspe