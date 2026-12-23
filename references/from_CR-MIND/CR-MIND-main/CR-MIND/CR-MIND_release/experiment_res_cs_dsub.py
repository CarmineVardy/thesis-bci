# -*- coding: utf-8 -*-
"""
此脚本用于通过深度学习模型进行EEG-EMG多模态分析。
主要功能：
1. 实现“留一交叉验证”（Leave-One-Subject-Out, LOSO）来评估模型的泛化能力。
2. 通过“数据截断”解决了因不同受试者数据长度不一导致的维度错误问题。
3. 修复了对Dataset对象进行非法切片操作的TypeError。
4. 修复了torch.stack接收numpy数组的TypeError。
"""
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skorch.utils import to_device
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

# --- 假设这些是您项目中的自定义模块 ---
# 请确保这些文件存在于您的项目目录中
# from ml_models import FBCSP, fft_feature_extract
from dataset.dataset_loader import DatasetMultiModal
from old_models import EMGCnn, EEGCnn, EEGEMGCrossAttentionFusion, EEGNetRp, EEGEMGConcatFusion, EEGEMGFEATURE_clip
from models import EEGEMGFEATURE_RES_CS, EEGEMGFEATURE_RES
from utils import get_logger, prepare_dataset, dict2jsonfile, visualize_emg_overlay, visualize_reconstruction, \
    normalize_time_series
from config import SUBJECTS

# --- 模块导入结束 ---

cuda = torch.cuda.is_available()

# 训练超参数
n_epochs = 200
lr = 0.001  # 根据原始代码调整回0.0001
batch_size = 64
device = 'cuda' if cuda else 'cpu'
print(f"device: {device}")
lrd = False

# 固定随机种子以保证结果可复现
seed = 10
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)


def experiment_restruction(dataset_name, paradigm_type, modal_type, save_result, model_type):
    time_stamp = datetime.now().strftime('%Y%m%d%H%M%S')
    save_dir = f'./save/{dataset_name}/{modal_type}/{paradigm_type}/'
    save_file = f'result_{time_stamp}_{model_type}_LOSO'
    logger = get_logger(save_result, save_dir, f'{save_file}.log')
    logger.info(f"超参数: n_epochs:{n_epochs} lr:{lr} batch_size:{batch_size}")
    logger.info("正在使用“留一交叉验证”(LOSO)方法。")
    log_model_structure = False

    subject_ids = SUBJECTS[dataset_name]
    if isinstance(subject_ids, dict):
        subject_ids = subject_ids[paradigm_type]

    min_times_eeg = float('inf')
    min_times_emg = float('inf')

    ref_loader = DatasetMultiModal(dataset_name=dataset_name, subject_id=subject_ids[0], paradigm_type=paradigm_type,
                                   modal_type=modal_type)
    n_chans_eeg, n_chans_emg = ref_loader.n_chans_eeg, ref_loader.n_chans_emg

    for subject_id in subject_ids:
        dataset = DatasetMultiModal(
            dataset_name=dataset_name, subject_id=subject_id,
            paradigm_type=paradigm_type, modal_type=modal_type
        )
        if hasattr(dataset, 'n_times_eeg') and dataset.n_times_eeg > 0:
            min_times_eeg = min(min_times_eeg, dataset.n_times_eeg)
        if hasattr(dataset, 'n_times_emg') and dataset.n_times_emg > 0:
            min_times_emg = min(min_times_emg, dataset.n_times_emg)

    if min_times_eeg == float('inf'): min_times_eeg = 0
    if min_times_emg == float('inf'): min_times_emg = 0

    logger.info(f"为保证数据维度一致，所有试验将截断至最短长度。 EEG: {min_times_eeg}, EMG: {min_times_emg}")

    fold_metrics = []

    for i, test_subject in enumerate(subject_ids):
        logger.info(f"LOSO Fold {i + 1}/{len(subject_ids)}: 正在测试受试者 {test_subject}")

        fixed_training_pool = []
    
        train_subjects = [s for s in fixed_training_pool if s != test_subject]

        logger.info(f"训练被试 (Train Subjects): {train_subjects}")
        logger.info(f"测试被试 (Test Subject): {test_subject}")

        train_eeg_list, train_emg_list, train_y_list = [], [], []
        for train_subject in train_subjects:
            dataset = DatasetMultiModal(
                dataset_name=dataset_name, subject_id=train_subject,
                paradigm_type=paradigm_type, modal_type=modal_type
            )

            # --- 最终修复: 使用 np.array() 来堆叠Numpy数组 ---
            if hasattr(dataset, 'eeg_dataset') and dataset.eeg_dataset is not None:
                all_eeg_items = [item[0] for item in dataset.eeg_dataset]
                # 使用Numpy的函数来处理Numpy数组列表
                raw_eeg_data = np.array(all_eeg_items)
                train_eeg_list.append(raw_eeg_data[:, :, :min_times_eeg])

            if hasattr(dataset, 'emg_dataset') and dataset.emg_dataset is not None:
                all_emg_items = [item[0] for item in dataset.emg_dataset]
                raw_emg_data = np.array(all_emg_items)
                train_emg_list.append(raw_emg_data[:, :, :min_times_emg])

            train_y_list.append(dataset.y)

        X_eeg_train = np.concatenate(train_eeg_list, axis=0) if train_eeg_list else None
        X_emg_train = np.concatenate(train_emg_list, axis=0) if train_emg_list else None
        y_train = np.concatenate(train_y_list, axis=0)

        test_dataset_loader = DatasetMultiModal(
            dataset_name=dataset_name, subject_id=test_subject,
            paradigm_type=paradigm_type, modal_type=modal_type
        )

        # --- 最终修复: 同样地处理测试数据 ---
        X_eeg_test, X_emg_test = None, None
        if hasattr(test_dataset_loader, 'eeg_dataset') and test_dataset_loader.eeg_dataset is not None:
            all_eeg_test_items = [item[0] for item in test_dataset_loader.eeg_dataset]
            raw_eeg_test_data = np.array(all_eeg_test_items)
            X_eeg_test = raw_eeg_test_data[:, :, :min_times_eeg]

        if hasattr(test_dataset_loader, 'emg_dataset') and test_dataset_loader.emg_dataset is not None:
            all_emg_test_items = [item[0] for item in test_dataset_loader.emg_dataset]
            raw_emg_test_data = np.array(all_emg_test_items)
            X_emg_test = raw_emg_test_data[:, :, :min_times_emg]

        y_test = test_dataset_loader.y
        y_test = np.array(y_test)  # <--- 添加这一行

        # 创建最终的TensorDataset，并确保数据类型正确
        if modal_type == 'eeg_emg':
            train_dataset = TensorDataset(torch.from_numpy(X_eeg_train).float(), torch.from_numpy(X_emg_train).float(),
                                          torch.from_numpy(y_train).long())
            test_dataset = TensorDataset(torch.from_numpy(X_eeg_test).float(), torch.from_numpy(X_emg_test).float(),
                                         torch.from_numpy(y_test).long())
        elif modal_type == 'eeg':
            train_dataset = TensorDataset(torch.from_numpy(X_eeg_train).float(), torch.from_numpy(y_train).long())
            test_dataset = TensorDataset(torch.from_numpy(X_eeg_test).float(), torch.from_numpy(y_test).long())
        elif modal_type == 'emg':
            train_dataset = TensorDataset(torch.from_numpy(X_emg_train).float(), torch.from_numpy(y_train).long())
            test_dataset = TensorDataset(torch.from_numpy(X_emg_test).float(), torch.from_numpy(y_test).long())
        else:
            raise ValueError(f"不支持的模态类型: '{modal_type}'")

        iterator_train = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        iterator_test = DataLoader(test_dataset, batch_size=batch_size)

        n_classes = {
            'arm_reaching': 4, 'multigrasp_MI': 3, 'multigrasp_realMove': 3,
            'lifting': 3, 'reaching_realMove': 6,
        }.get(paradigm_type, 2)

        model = select_model(modal_type, model_type, n_chans_eeg, n_chans_emg, min_times_eeg, min_times_emg, n_classes)
        model = to_device(model, device)
        if not log_model_structure:
            logger.info(f"模型结构: {model.__repr__()}")
            total_params, trainable_params = count_model_parameters(model)
            logger.info(f"模型参数量: 总参数 = {total_params:,}, 可训练参数 = {trainable_params:,}")
            logger.info(f"模型参数量(MB): 总参数 = {total_params * 4 / 1024 / 1024:.2f} MB")
            log_model_structure = True

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
        scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs - 1) if lrd else None
        criterion = torch.nn.CrossEntropyLoss()

        best_metrics = {'accuracy': 0}
        for epoch in range(1, n_epochs + 1):
            train_metrics = train_phase(model, iterator_train, criterion, optimizer, scheduler, modal_type)
            val_metrics = evaluate_phase(model, iterator_test, criterion, modal_type)
            if val_metrics['accuracy'] > best_metrics['accuracy']:
                best_metrics = val_metrics

            logger.debug(
                f"fold {i + 1}/{len(subject_ids)} | epoch {epoch:03d}/{n_epochs:03d} | "
                f"train acc {train_metrics['accuracy']:.4f} | "
                f"val acc {val_metrics['accuracy']:.4f}"
            )

        logger.info(f"Fold {i + 1} (S{test_subject}) 最佳准确率: {best_metrics['accuracy']:.4f}")
        logger.info(best_metrics)
        fold_metrics.append(best_metrics)

    avg_metrics = cal_avg_metrics(fold_metrics)
    logger.info(f'最终LOSO平均准确率: {avg_metrics["accuracy"]:.4f}')
    logger.info(f'平均 mae loss: {avg_metrics["avg_mae_loss"]:.4f} | '
                f'平均 mse loss: {avg_metrics["avg_mse_loss"]:.4f} | '
                f'平均 freq loss: {avg_metrics["avg_freq_loss"]:.4f} | '
                f'平均 snr: {avg_metrics["avg_snr"]:.4f}')

    results_to_save = {f"test_subject_{s}": m for s, m in zip(subject_ids, fold_metrics)}
    dict2jsonfile(results_to_save, save_dir + f'{save_file}.json')


# ... [select_model, train_phase, evaluate_phase, cal_avg_metrics, contrastive_loss 等函数保持不变] ...
def select_model(modal_type, model_type, n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_classes):
    if modal_type == 'eeg':
        return EEGCnn(n_chans=n_chans_eeg, n_outputs=n_classes, n_times=n_times_eeg)
    elif modal_type == 'emg':
        return EMGCnn(n_chans=n_chans_emg, n_outputs=n_classes, n_times=n_times_emg)
    else:
        assert modal_type == 'eeg_emg'
        if model_type == 'STCAF':
            return EEGEMGCrossAttentionFusion(n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs=n_classes)
        elif model_type == 'CF':
            return EEGEMGConcatFusion(n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs=n_classes)
        elif model_type == 'Clip':
            return EEGEMGFEATURE_clip(n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs=n_classes)
        elif model_type == 'RES':
            return EEGEMGFEATURE_RES(n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs=n_classes)
        elif model_type == 'RES_CS':
            return EEGEMGFEATURE_RES_CS(n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs=n_classes)
        else:
            raise ValueError("未知的多模态模型类型")


def train_phase(model, iterator, criterion, optimizer, scheduler, modal_type):
    model.train()
    total_loss, total_loss_cls, total_loss_cont, total_loss_res = 0.0, 0.0, 0.0, 0.0
    total_mae_loss, total_mse_loss, total_freq_loss, total_snr = 0.0, 0.0, 0.0, 0.0
    all_y_pred, all_y = [], []

    if modal_type in ('eeg', 'emg'):
        for Xi, yi in iterator:
            Xi, yi = to_device(Xi, device), to_device(yi, device)
            optimizer.zero_grad()
            y_prob = model(Xi)
            loss = criterion(y_prob, yi)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            y_pred = torch.argmax(y_prob, dim=1)
            all_y_pred.extend(y_pred.cpu().numpy())
            all_y.extend(yi.cpu().numpy())
    else:  # 多模态
        for X_eeg_i, X_emg_i, yi in iterator:
            X_eeg_i, X_emg_i, yi = to_device(X_eeg_i, device), to_device(X_emg_i, device), to_device(yi, device)
            optimizer.zero_grad()
            z_eeg, z_emg, logits, reconstructed_emg, mae_loss, mse_loss, freq_loss, snr = model(X_eeg_i, X_emg_i)
            loss_cls = criterion(logits, yi)
            loss_cont = contrastive_loss(z_eeg, z_emg)
            loss_res = mse_loss + 0.3 * freq_loss
            loss = loss_cls + 0.5 * (loss_cont + loss_res)
            loss.backward()
            optimizer.step()
            total_loss += loss.item();
            total_loss_cls += loss_cls.item();
            total_loss_cont += loss_cont.item()
            total_loss_res += loss_res.item();
            total_mae_loss += mae_loss.item();
            total_mse_loss += mse_loss.item()
            total_freq_loss += freq_loss.item();
            total_snr += snr.item()
            y_pred = torch.argmax(logits, dim=1)
            all_y_pred.extend(y_pred.cpu().numpy())
            all_y.extend(yi.cpu().numpy())

    if scheduler:
        scheduler.step()

    cm = confusion_matrix(all_y, all_y_pred)
    tn, fp, fn, tp = {}, {}, {}, {}
    n_classes = cm.shape[0]
    for i in range(n_classes):
        tp[i] = cm[i, i]
        fp[i] = cm[:, i].sum() - tp[i]
        fn[i] = cm[i, :].sum() - tp[i]
        tn[i] = cm.sum() - (tp[i] + fp[i] + fn[i])

    accuracy = accuracy_score(all_y, all_y_pred)
    precision = precision_score(all_y, all_y_pred, average='weighted', zero_division=0)
    recall = recall_score(all_y, all_y_pred, average='weighted', zero_division=0)
    f1 = f1_score(all_y, all_y_pred, average='weighted', zero_division=0)

    num_samples = len(all_y) if all_y else 1
    metrics = {
        'loss': total_loss / num_samples, 'avg_cls_loss': total_loss_cls / num_samples,
        'avg_cont_loss': total_loss_cont / num_samples, 'avg_res_loss': total_loss_res / num_samples,
        'avg_mae_loss': total_mae_loss / num_samples, 'avg_mse_loss': total_mse_loss / num_samples,
        'avg_freq_loss': total_freq_loss / num_samples, 'avg_snr': total_snr / num_samples,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'cur_lr': optimizer.param_groups[0]['lr'],
    }
    return metrics


def evaluate_phase(model, iterator, criterion, modal_type):
    model.eval()
    total_loss, total_cls_loss, total_cont_loss, total_res_loss = 0.0, 0.0, 0.0, 0.0
    total_mae_loss, total_mse_loss, total_freq_loss, total_snr = 0.0, 0.0, 0.0, 0.0
    all_y_pred, all_y = [], []
    with torch.no_grad():
        if modal_type in ('eeg', 'emg'):
            for Xi, yi in iterator:
                Xi, yi = to_device(Xi, device), to_device(yi, device)
                y_prob = model(Xi)
                loss = criterion(y_prob, yi)
                total_loss += loss.item()
                y_pred = y_prob.argmax(dim=1)
                all_y_pred.extend(y_pred.cpu().numpy())
                all_y.extend(yi.cpu().numpy())
        else:  # 多模态
            for X_eeg_i, X_emg_i, yi in iterator:
                X_eeg_i, X_emg_i, yi = to_device(X_eeg_i, device), to_device(X_emg_i, device), to_device(yi, device)
                z_eeg, z_emg, y_prob, reconstructed_emg, mae_loss, mse_loss, freq_loss, snr = model(X_eeg_i, X_emg_i)
                loss_cls = criterion(y_prob, yi)
                loss_cont = contrastive_loss(z_eeg, z_emg)
                loss_res = mse_loss + 0.3 * freq_loss
                loss = loss_cls + (loss_cont + loss_res)
                total_loss += loss.item();
                total_cls_loss += loss_cls.item();
                total_cont_loss += loss_cont.item()
                total_res_loss += loss_res.item();
                total_mae_loss += mae_loss.item();
                total_mse_loss += mse_loss.item()
                total_freq_loss += freq_loss.item();
                total_snr += snr.item()
                y_pred = y_prob.argmax(dim=1)
                all_y_pred.extend(y_pred.cpu().numpy())
                all_y.extend(yi.cpu().numpy())

    cm = confusion_matrix(all_y, all_y_pred)
    tn, fp, fn, tp = {}, {}, {}, {}
    n_classes = cm.shape[0]
    for i in range(n_classes):
        tp[i] = cm[i, i]
        fp[i] = cm[:, i].sum() - tp[i]
        fn[i] = cm[i, :].sum() - tp[i]
        tn[i] = cm.sum() - (tp[i] + fp[i] + fn[i])

    accuracy = accuracy_score(all_y, all_y_pred)
    precision = precision_score(all_y, all_y_pred, average='weighted', zero_division=0)
    recall = recall_score(all_y, all_y_pred, average='weighted', zero_division=0)
    f1 = f1_score(all_y, all_y_pred, average='weighted', zero_division=0)

    num_samples = len(all_y) if all_y else 1
    metrics = {
        'loss': total_loss / num_samples, 'avg_cls_loss': total_cls_loss / num_samples,
        'avg_cont_loss': total_cont_loss / num_samples, 'avg_res_loss': total_res_loss / num_samples,
        'avg_mae_loss': total_mae_loss / num_samples, 'avg_mse_loss': total_mse_loss / num_samples,
        'avg_freq_loss': total_freq_loss / num_samples, 'avg_snr': total_snr / num_samples,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }
    return metrics


def cal_avg_metrics(metrics_list):
    if isinstance(metrics_list, dict):
        metrics_list = list(metrics_list.values())
    if not metrics_list:
        return {}

    avg_metrics = {key: 0.0 for key in metrics_list[0] if isinstance(metrics_list[0][key], (int, float))}
    cm_keys = ['tn', 'fp', 'fn', 'tp']
    for key in cm_keys:
        avg_metrics[key] = {}

    num_metrics = len(metrics_list)
    for metrics in metrics_list:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                avg_metrics.setdefault(key, 0.0)
                avg_metrics[key] += value
            elif isinstance(value, dict) and key in cm_keys:
                for i, v_i in value.items():
                    avg_metrics[key].setdefault(i, 0)
                    avg_metrics[key][i] += v_i

    for key, value in avg_metrics.items():
        if isinstance(value, dict):
            for i in value:
                value[i] /= num_metrics
        else:
            avg_metrics[key] /= num_metrics
    return avg_metrics


def contrastive_loss(z1, z2, temperature=0.3):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = torch.mm(z1, z2.T) / temperature
    labels = torch.arange(z1.size(0)).to(z1.device)
    loss = nn.CrossEntropyLoss()(logits, labels)
    return loss


def count_model_parameters(model):
    """
    计算模型的参数量
    返回总参数量和可训练参数量
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# --- 程序入口 ---
if __name__ == '__main__':
    experiment_restruction(
        dataset_name='eegheal',
        paradigm_type='lifting',
        modal_type='eeg_emg',
        save_result='save',
        model_type='RES_CS'
    )