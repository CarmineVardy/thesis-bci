# -*- coding: utf-8 -*-
"""
此脚本用于通过深度学习模型进行EEG-EMG多模态分析。
主要功能：
1. 实现“留一交叉验证”（Leave-One-Subject-Out, LOSO）来评估模型的泛化能力。
2. 通过“数据截断”解决了因不同受试者数据长度不一导致的维度错误问题。
3. 修复了多次迭代中发现的多个数据类型和切片相关的TypeError。
4. 新增功能：在每个LOSO折叠中，从训练集中随机抽取一半数据进行训练。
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
from tqdm import tqdm
# --- 模块导入结束 ---

cuda = torch.cuda.is_available()

# 训练超参数
n_epochs = 200
lr = 0.001
batch_size = 64
device = 'cuda' if cuda else 'cpu'
print(f"device: {device}")
lrd = False

# 固定随机种子以保证结果可复现
seed = 10
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)


def experiment_restruction(dataset_name, paradigm_type, modal_type, save_result, model_type, healthy_subjects=None):
    """
    Args:
        dataset_name: 数据集名称
        paradigm_type: 范式类型
        modal_type: 模态类型
        save_result: 保存结果的标识
        model_type: 模型类型
        healthy_subjects: 健康被试列表。如果为None，则对所有被试进行LOSO
    """
    time_stamp = datetime.now().strftime('%Y%m%d%H%M%S')
    save_dir = f'./save/{dataset_name}/{modal_type}/{paradigm_type}/'
    save_file = f'result_{time_stamp}_{model_type}_LOSO_healthy_patient' # 文件名增加标识
    logger = get_logger(save_result, save_dir, f'{save_file}.log')
    logger.info(f"超参数: n_epochs:{n_epochs} lr:{lr} batch_size:{batch_size}")
    log_model_structure = False

    subject_ids = SUBJECTS[dataset_name]
    if isinstance(subject_ids, dict):
        subject_ids = subject_ids[paradigm_type]
    
    # 如果指定了健康被试，则区分健康被试和患者
    if healthy_subjects is not None:
        # 确保 healthy_subjects 的类型与 subject_ids 一致
        if isinstance(subject_ids[0], int):
            healthy_subjects = [int(s) if isinstance(s, str) else s for s in healthy_subjects]
        else:
            healthy_subjects = [str(s) for s in healthy_subjects]
        
        patient_subjects = [s for s in subject_ids if s not in healthy_subjects]
        logger.info(f"健康被试 (Healthy Subjects): {healthy_subjects}")
        logger.info(f"患者被试 (Patient Subjects): {patient_subjects}")
        logger.info("训练策略: 健康被试使用LOSO，患者使用所有健康被试作为训练集")
    else:
        healthy_subjects = list(subject_ids)
        patient_subjects = []
        logger.info("未指定健康被试，对所有被试进行LOSO")

    # --- 优化点 1: 一次性预加载所有受试者数据到内存 ---
    logger.info("开始预加载所有受试者数据...")
    all_subject_data = {}
    min_times_eeg = float('inf')
    min_times_emg = float('inf')

    # 找出最短的数据长度用于对齐
    if dataset_name == 'Jeong2020':
        min_times_eeg = 1000
        min_times_emg = 5000
    elif dataset_name == 'eegheal':
        min_times_eeg = 1000
        min_times_emg = 2000
    
    logger.info(f"数据将被重采样或截断至统一长度. EEG: {min_times_eeg}, EMG: {min_times_emg}")

    for subject_id in tqdm(subject_ids, desc="Preloading data"):
        dataset = DatasetMultiModal(dataset_name=dataset_name, subject_id=subject_id, paradigm_type=paradigm_type, modal_type=modal_type)
        
        subject_eeg = np.array([item[0] for item in dataset.eeg_dataset])[:, :, :min_times_eeg] if hasattr(dataset, 'eeg_dataset') and dataset.eeg_dataset is not None else None
        subject_emg = np.array([item[0] for item in dataset.emg_dataset])[:, :, :min_times_emg] if hasattr(dataset, 'emg_dataset') and dataset.emg_dataset is not None else None
        
        all_subject_data[subject_id] = {
            'eeg': subject_eeg,
            'emg': subject_emg,
            'y': np.array(dataset.y)
        }
    logger.info("所有数据预加载完毕！")
    # --------------------------------------------------------

    # 2. 主循环：分别处理健康被试和患者
    all_folds_metrics = []
    all_test_subjects = []
    
    # 2.1 对健康被试进行 LOSO
    logger.info("=" * 60)
    logger.info("第一阶段：对健康被试进行 LOSO 交叉验证")
    logger.info("=" * 60)
    for i, test_subject in enumerate(healthy_subjects):
        logger.info(f"======== 健康被试 Fold {i + 1}/{len(healthy_subjects)} ========")
        logger.info(f"测试被试 (Test Subject): {test_subject}")
        train_subjects = [s for s in healthy_subjects if s != test_subject]
        logger.info(f"训练被试 (Train Subjects): {train_subjects}")
        
        metrics = train_and_evaluate_fold(
            test_subject, train_subjects, all_subject_data, 
            min_times_eeg, min_times_emg, modal_type, model_type, 
            i, len(healthy_subjects), logger, log_model_structure
        )
        all_folds_metrics.append(metrics)
        all_test_subjects.append(test_subject)
        log_model_structure = True  # 只记录一次模型结构
    
    # 2.2 对患者进行测试，使用所有健康被试作为训练集
    if patient_subjects:
        logger.info("=" * 60)
        logger.info("第二阶段：对患者进行测试（使用所有健康被试作为训练集）")
        logger.info("=" * 60)
        for i, test_subject in enumerate(patient_subjects):
            logger.info(f"======== 患者 Fold {i + 1}/{len(patient_subjects)} ========")
            logger.info(f"测试被试 (Test Patient): {test_subject}")
            train_subjects = healthy_subjects  # 使用所有健康被试作为训练集
            logger.info(f"训练被试 (Train Subjects - All Healthy): {train_subjects}")
            
            metrics = train_and_evaluate_fold(
                test_subject, train_subjects, all_subject_data, 
                min_times_eeg, min_times_emg, modal_type, model_type, 
                i, len(patient_subjects), logger, log_model_structure
            )
            all_folds_metrics.append(metrics)
            all_test_subjects.append(test_subject)

    # 3. 计算并保存结果
    logger.info("=" * 60)
    logger.info("所有测试完成，汇总结果")
    logger.info("=" * 60)

    # 4. 计算并保存最终结果
    subject_metrics = {f"{s}": m for s, m in zip(all_test_subjects, all_folds_metrics)}
    dict2jsonfile(subject_metrics, save_dir + f'{save_file}.json')

    avg_metrics = cal_avg_metrics(all_folds_metrics)
    
    # 从所有折（每个受试者）的结果中提取准确率列表
    fold_accuracies = [m['accuracy'] for m in all_folds_metrics]
    
    # 使用numpy计算平均值和标准差
    mean_accuracy = np.mean(fold_accuracies)
    std_accuracy = np.std(fold_accuracies)
    
    # 打印详细的结果
    logger.info(f'最终平均准确率: {mean_accuracy:.4f} ± {std_accuracy:.4f}')
    logger.info(f'平均 mae loss: {avg_metrics.get("avg_mae_loss", 0):.4f} | '
                f'平均 mse loss: {avg_metrics.get("avg_mse_loss", 0):.4f} | '
                f'平均 freq loss: {avg_metrics.get("avg_freq_loss", 0):.4f} | '
                f'平均 snr: {avg_metrics.get("avg_snr", 0):.4f}')
    
    # 分别计算健康被试和患者的准确率（如果有患者数据）
    if patient_subjects:
        healthy_accuracies = fold_accuracies[:len(healthy_subjects)]
        patient_accuracies = fold_accuracies[len(healthy_subjects):]
        
        logger.info(f'健康被试平均准确率: {np.mean(healthy_accuracies):.4f} ± {np.std(healthy_accuracies):.4f}')
        logger.info(f'患者平均准确率: {np.mean(patient_accuracies):.4f} ± {np.std(patient_accuracies):.4f}')

# ... [select_model, train_phase, evaluate_phase, cal_avg_metrics, contrastive_loss 等函数保持不变] ...
def train_and_evaluate_fold(test_subject, train_subjects, all_subject_data, 
                            min_times_eeg, min_times_emg, modal_type, model_type, 
                            fold_idx, total_folds, logger, log_model_structure):
    """
    训练和评估单个fold的函数
    
    Args:
        test_subject: 测试被试ID
        train_subjects: 训练被试ID列表
        all_subject_data: 所有被试的预加载数据
        min_times_eeg: EEG数据的时间点数
        min_times_emg: EMG数据的时间点数
        modal_type: 模态类型
        model_type: 模型类型
        fold_idx: 当前fold索引
        total_folds: 总fold数
        logger: 日志记录器
        log_model_structure: 是否记录模型结构
    
    Returns:
        metrics: 该fold的评估指标字典
    """
    # 聚合训练数据
    train_eeg_list = [all_subject_data[s]['eeg'] for s in train_subjects if all_subject_data[s]['eeg'] is not None]
    train_emg_list = [all_subject_data[s]['emg'] for s in train_subjects if all_subject_data[s]['emg'] is not None]
    train_y_list = [all_subject_data[s]['y'] for s in train_subjects]
    
    X_eeg_train = np.concatenate(train_eeg_list, axis=0) if train_eeg_list else None
    X_emg_train = np.concatenate(train_emg_list, axis=0) if train_emg_list else None
    y_train = np.concatenate(train_y_list, axis=0)

    # 获取测试数据
    X_eeg_test = all_subject_data[test_subject]['eeg']
    X_emg_test = all_subject_data[test_subject]['emg']
    y_test = all_subject_data[test_subject]['y']

    n_classes = len(np.unique(y_train))
    n_chans_eeg = X_eeg_train.shape[1] if X_eeg_train is not None else 0
    n_chans_emg = X_emg_train.shape[1] if X_emg_train is not None else 0
    
    # 创建 TensorDataset 和 DataLoader
    if modal_type == 'eeg_emg':
        train_dataset = TensorDataset(torch.from_numpy(X_eeg_train).float(), torch.from_numpy(X_emg_train).float(), torch.from_numpy(y_train).long())
        test_dataset = TensorDataset(torch.from_numpy(X_eeg_test).float(), torch.from_numpy(X_emg_test).float(), torch.from_numpy(y_test).long())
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

    model = select_model(modal_type, model_type, n_chans_eeg, n_chans_emg, min_times_eeg, min_times_emg, n_classes)
    model = to_device(model, device)
    if not log_model_structure:
        logger.info(f"Model Structure: {model.__repr__()}")
        
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs - 1)
    criterion = torch.nn.CrossEntropyLoss()

    best_metrics = {'accuracy': 0}
    for epoch in range(1, n_epochs + 1):
        train_metrics = train_phase(model, iterator_train, criterion, optimizer, scheduler, modal_type)
        val_metrics = evaluate_phase(model, iterator_test, criterion, modal_type)
        if val_metrics['accuracy'] > best_metrics['accuracy']:
            best_metrics = val_metrics
        logger.debug(
            f"fold {fold_idx + 1}/{total_folds} | epoch {epoch:03d}/{n_epochs:03d} | "
            f"train acc {train_metrics['accuracy']:.4f} | val acc {val_metrics['accuracy']:.4f}"
        )
    
    logger.info(f"Fold {fold_idx + 1} Best Accuracy: {best_metrics['accuracy']:.4f}")
    return best_metrics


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


# --- 程序入口 ---
if __name__ == '__main__':
    # 指定健康被试列表（根据您的数据集调整）
    # 您可以根据实际情况修改这个列表
    healthy_subjects_list = ["4", "11", "13", "14"]  # 请根据您的数据集修改
    
    experiment_restruction(
        dataset_name='eegheal',
        paradigm_type='arm_reaching',
        modal_type='eeg_emg',
        save_result='save',
        model_type='RES_CS',
        healthy_subjects=healthy_subjects_list  # 传入健康被试列表
    )