# -*- coding: utf-8 -*-
"""
此脚本用于通过深度学习模型进行EEG-EMG多模态分析（受试内交叉验证）。
主要功能：
1. 对每个受试单独进行4折交叉验证（Within-Subject Cross-Validation）。
2. 通过"数据截断"解决了因不同受试者数据长度不一导致的维度错误问题。
3. 评估模型在单个受试内的表现，而非跨受试泛化能力。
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
lr = 0.001
batch_size = 64
device = 'cuda' if cuda else 'cpu'
print(f"device: {device}")
lrd = False
n_folds = 4  # 4折交叉验证

# 固定随机种子以保证结果可复现
seed = 10
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)


def experiment_within_subject(dataset_name, paradigm_type, modal_type, save_result, model_type):
    """
    对每个受试进行受试内4折交叉验证
    """
    time_stamp = datetime.now().strftime('%Y%m%d%H%M%S')
    save_dir = f'./save/{dataset_name}/{modal_type}/{paradigm_type}/'
    save_file = f'result_{time_stamp}_{model_type}_within_subject_{n_folds}fold'
    logger = get_logger(save_result, save_dir, f'{save_file}.log')
    logger.info(f"超参数: n_epochs:{n_epochs} lr:{lr} batch_size:{batch_size}")
    logger.info(f"正在使用受试内{n_folds}折交叉验证方法（Within-Subject Cross-Validation）。")
    log_model_structure = False

    subject_ids = SUBJECTS[dataset_name]
    if isinstance(subject_ids, dict):
        subject_ids = subject_ids[paradigm_type]

    # 存储每个受试的结果
    all_subject_results = {}
    all_subject_avg_accuracies = []

    # 遍历每个受试
    for subject_idx, subject_id in enumerate(subject_ids):
        logger.info("=" * 60)
        logger.info(f"受试 {subject_idx + 1}/{len(subject_ids)}: {subject_id}")
        logger.info("=" * 60)

        # 加载该受试的数据
        dataset = DatasetMultiModal(
            dataset_name=dataset_name, 
            subject_id=subject_id,
            paradigm_type=paradigm_type, 
            modal_type=modal_type
        )

        # 获取数据的最短长度（该受试的数据）
        if modal_type == 'eeg_emg' or modal_type == 'eeg':
            min_times_eeg = dataset.n_times_eeg if hasattr(dataset, 'n_times_eeg') else 0
            n_chans_eeg = dataset.n_chans_eeg if hasattr(dataset, 'n_chans_eeg') else 0
        else:
            min_times_eeg = 0
            n_chans_eeg = 0

        if modal_type == 'eeg_emg' or modal_type == 'emg':
            min_times_emg = dataset.n_times_emg if hasattr(dataset, 'n_times_emg') else 0
            n_chans_emg = dataset.n_chans_emg if hasattr(dataset, 'n_chans_emg') else 0
        else:
            min_times_emg = 0
            n_chans_emg = 0

        logger.info(f"数据维度: EEG({n_chans_eeg}x{min_times_eeg}), EMG({n_chans_emg}x{min_times_emg})")

        # 准备该受试的数据
        X_eeg, X_emg = None, None
        if hasattr(dataset, 'eeg_dataset') and dataset.eeg_dataset is not None:
            all_eeg_items = [item[0] for item in dataset.eeg_dataset]
            X_eeg = np.array(all_eeg_items)[:, :, :min_times_eeg]

        if hasattr(dataset, 'emg_dataset') and dataset.emg_dataset is not None:
            all_emg_items = [item[0] for item in dataset.emg_dataset]
            X_emg = np.array(all_emg_items)[:, :, :min_times_emg]

        y = np.array(dataset.y)
        n_classes = len(np.unique(y))
        n_samples = len(y)

        logger.info(f"样本数: {n_samples}, 类别数: {n_classes}")

        # 检查样本数是否足够进行K折交叉验证
        if n_samples < n_folds:
            logger.warning(f"警告: 受试 {subject_id} 的样本数({n_samples})少于折数({n_folds})，跳过该受试。")
            continue

        # 进行4折交叉验证
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_metrics = []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.zeros(n_samples), y)):
            logger.info(f"  Fold {fold_idx + 1}/{n_folds}")

            # 创建训练集和测试集
            if modal_type == 'eeg_emg':
                X_eeg_train, X_eeg_test = X_eeg[train_idx], X_eeg[test_idx]
                X_emg_train, X_emg_test = X_emg[train_idx], X_emg[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                train_dataset = TensorDataset(
                    torch.from_numpy(X_eeg_train).float(),
                    torch.from_numpy(X_emg_train).float(),
                    torch.from_numpy(y_train).long()
                )
                test_dataset = TensorDataset(
                    torch.from_numpy(X_eeg_test).float(),
                    torch.from_numpy(X_emg_test).float(),
                    torch.from_numpy(y_test).long()
                )
            elif modal_type == 'eeg':
                X_eeg_train, X_eeg_test = X_eeg[train_idx], X_eeg[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                train_dataset = TensorDataset(
                    torch.from_numpy(X_eeg_train).float(),
                    torch.from_numpy(y_train).long()
                )
                test_dataset = TensorDataset(
                    torch.from_numpy(X_eeg_test).float(),
                    torch.from_numpy(y_test).long()
                )
            elif modal_type == 'emg':
                X_emg_train, X_emg_test = X_emg[train_idx], X_emg[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                train_dataset = TensorDataset(
                    torch.from_numpy(X_emg_train).float(),
                    torch.from_numpy(y_train).long()
                )
                test_dataset = TensorDataset(
                    torch.from_numpy(X_emg_test).float(),
                    torch.from_numpy(y_test).long()
                )
            else:
                raise ValueError(f"不支持的模态类型: '{modal_type}'")

            iterator_train = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            iterator_test = DataLoader(test_dataset, batch_size=batch_size)

            # 创建模型
            model = select_model(modal_type, model_type, n_chans_eeg, n_chans_emg, 
                               min_times_eeg, min_times_emg, n_classes)
            model = to_device(model, device)
            
            if not log_model_structure:
                logger.info(f"模型结构: {model.__repr__()}")
                log_model_structure = True

            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
            scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs - 1) if lrd else None
            criterion = torch.nn.CrossEntropyLoss()

            # 训练模型
            best_metrics = {'accuracy': 0}
            for epoch in range(1, n_epochs + 1):
                train_metrics = train_phase(model, iterator_train, criterion, optimizer, scheduler, modal_type)
                val_metrics = evaluate_phase(model, iterator_test, criterion, modal_type)
                
                if val_metrics['accuracy'] > best_metrics['accuracy']:
                    best_metrics = val_metrics

                if epoch % 50 == 0:
                    logger.debug(
                        f"  Fold {fold_idx + 1} | epoch {epoch:03d}/{n_epochs:03d} | "
                        f"train acc {train_metrics['accuracy']:.4f} | "
                        f"val acc {val_metrics['accuracy']:.4f}"
                    )

            logger.info(f"  Fold {fold_idx + 1} 最佳准确率: {best_metrics['accuracy']:.4f}")
            fold_metrics.append(best_metrics)

        # 计算该受试的平均准确率
        avg_metrics = cal_avg_metrics(fold_metrics)
        fold_accuracies = [m['accuracy'] for m in fold_metrics]
        mean_acc = np.mean(fold_accuracies)
        std_acc = np.std(fold_accuracies)

        logger.info(f"受试 {subject_id} 平均准确率: {mean_acc:.4f} ± {std_acc:.4f}")
        logger.info(f"  详细: {[f'{acc:.4f}' for acc in fold_accuracies]}")

        all_subject_results[subject_id] = {
            'fold_metrics': fold_metrics,
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc,
            'avg_metrics': avg_metrics
        }
        all_subject_avg_accuracies.append(mean_acc)

    # 计算所有受试的总体平均准确率
    logger.info("=" * 60)
    logger.info("所有受试结果汇总")
    logger.info("=" * 60)
    
    overall_mean_acc = np.mean(all_subject_avg_accuracies)
    overall_std_acc = np.std(all_subject_avg_accuracies)
    
    logger.info(f"总体平均准确率（所有受试）: {overall_mean_acc:.4f} ± {overall_std_acc:.4f}")
    
    # 输出每个受试的结果
    for subject_id, result in all_subject_results.items():
        logger.info(f"受试 {subject_id}: {result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}")

    # 保存结果
    results_to_save = {
        'overall_mean_accuracy': overall_mean_acc,
        'overall_std_accuracy': overall_std_acc,
        'subject_results': {
            str(subj): {
                'mean_accuracy': res['mean_accuracy'],
                'std_accuracy': res['std_accuracy'],
                'fold_accuracies': [m['accuracy'] for m in res['fold_metrics']]
            }
            for subj, res in all_subject_results.items()
        }
    }
    dict2jsonfile(results_to_save, save_dir + f'{save_file}.json')
    logger.info(f"结果已保存至: {save_dir + save_file}.json")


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
            total_loss += loss.item()
            total_loss_cls += loss_cls.item()
            total_loss_cont += loss_cont.item()
            total_loss_res += loss_res.item()
            total_mae_loss += mae_loss.item()
            total_mse_loss += mse_loss.item()
            total_freq_loss += freq_loss.item()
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
                total_loss += loss.item()
                total_cls_loss += loss_cls.item()
                total_cont_loss += loss_cont.item()
                total_res_loss += loss_res.item()
                total_mae_loss += mae_loss.item()
                total_mse_loss += mse_loss.item()
                total_freq_loss += freq_loss.item()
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


# --- 程序入口 ---
if __name__ == '__main__':
    experiment_within_subject(
        dataset_name='eegheal',
        paradigm_type='lifting',
        modal_type='eeg_emg',
        save_result='save',
        model_type='RES_CS'
    )

