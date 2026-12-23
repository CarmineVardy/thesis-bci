import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import argparse
import numpy as np
import json
import logging
from tqdm import tqdm
from datetime import datetime
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, Subset

from config import SUBJECTS
from dataset.dataset_loader import DatasetMultiModal
# =============================================================================
# 步骤 1: 导入您的模型和辅助函数
# =============================================================================
# 从您的模型文件中导入所有必要的类和函数
from models import CCRM_Full, info_nce_loss, stft_loss


# --- 用户自定义的辅助函数和类的占位符 ---
# 请确保这些导入路径是正确的，或者将您的函数定义复制到这里
# from utils import get_logger, prepare_dataset, dict2jsonfile
# from config import SUBJECTS
# from dataset.dataset_loader import DatasetMultiModal

# 为了让此脚本可以独立运行，我们先创建一些虚拟的占位符函数/类
# 【请务必】用您自己的实现替换掉这些占位符
def get_logger(save_result, save_dir, filename):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(save_dir, filename))])
    return logging.getLogger()


def dict2jsonfile(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

def get_args_parser():
    """配置实验参数"""
    parser = argparse.ArgumentParser(description='EEG-EMG Multimodal Training Framework')
    parser.add_argument('--dataset_name', default='eegheal', type=str)
    parser.add_argument('--paradigm_type', default='lifting', type=str)
    parser.add_argument('--modal_type', default='eeg_emg', type=str, help='模态类型 (eeg, emg, 或 eeg_emg)')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--alpha', default=0.5, type=float, help='重建损失的权重 (Lr)')
    parser.add_argument('--gamma', default=1.0, type=float, help='分类损失的权重 (Lc)')
    parser.add_argument('--beta', default=0.5, type=float, help='频域损失在重建损失中的权重')
    parser.add_argument('--save_path', default='./save', type=str)
    parser.add_argument('--seed', default=42, type=int)
    args = parser.parse_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return args


def train_one_epoch(model, dataloader, optimizer, device, epoch, args):
    """为CCRM_Full模型定制的训练函数"""
    model.train()  # 设置为训练模式
    total_loss, total_c, total_i, total_r = 0, 0, 0, 0
    all_preds, all_labels = [], []

    # 使用tqdm显示进度条
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]")

    for eeg, emg, labels in progress_bar:
        eeg, emg, labels = eeg.to(device), emg.to(device), labels.to(device)

        optimizer.zero_grad()

        # 前向传播，注意这里没有传入verbose参数
        z_eeg, z_emg, reconstructed_emg, logits = model(eeg, emg)

        # 计算损失
        loss_c = F.cross_entropy(logits, labels)
        loss_i = info_nce_loss(z_eeg, z_emg)
        loss_r = F.mse_loss(reconstructed_emg, emg) + args.beta * stft_loss(emg, reconstructed_emg)

        # 根据权重合并总损失
        loss = args.gamma * loss_c + loss_i + args.alpha * loss_r

        # 反向传播
        loss.backward()
        optimizer.step()

        # 记录损失
        total_loss += loss.item()
        total_c += loss_c.item()
        total_i += loss_i.item()
        total_r += loss_r.item()

        # 记录预测和真实标签用于计算准确率
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # 更新进度条信息
        progress_bar.set_postfix({
            'Loss': f"{total_loss / len(progress_bar):.4f}",
            'Lc': f"{total_c / len(progress_bar):.4f}",  # 分类损失
            'Li': f"{total_i / len(progress_bar):.4f}",  # 对比损失
            'Lr': f"{total_r / len(progress_bar):.4f}"  # 重建损失
        })

    accuracy = accuracy_score(all_labels, all_preds)

    # 返回一个包含训练损失和准确率的字典
    return {'loss': total_loss / len(dataloader), 'accuracy': accuracy}


@torch.no_grad()
def evaluate(model, dataloader, device, args):
    """为CCRM_Full模型定制的评估函数"""
    model.eval()
    all_preds, all_labels = [], []

    for eeg, emg, labels in dataloader:
        eeg, emg = eeg.to(device), emg.to(device)
        _, _, _, logits = model(eeg, emg)

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return {'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
            'recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
            'f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0)}


def main(args):
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed(args.seed)

    # 设置日志和保存路径
    time_stamp = datetime.now().strftime('%Y%m%d%H%M%S')
    save_dir = os.path.join(args.save_path, args.dataset_name, 'eeg_emg', args.paradigm_type)
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(True, save_dir, f'result_{time_stamp}.log')

    logger.info("实验参数配置: %s", args)

    subject_ids = SUBJECTS[args.dataset_name]
    if isinstance(subject_ids, dict):
        subject_ids = subject_ids[args.paradigm_type]
    subject_metrics = {}

    for subject in subject_ids:
        logger.info(f"\n===== 开始处理受试者: {subject} =====")

        full_dataset = DatasetMultiModal(
            dataset_name=args.dataset_name, subject_id=subject,
            paradigm_type=args.paradigm_type, modal_type=args.modal_type
        )
        num_classes = {
            'arm_reaching': 4,
            'multigrasp_MI': 3,
            'multigrasp_realMove': 3,
            'lifting': 3,
            'reaching_realMove': 6,
        }.get(args.paradigm_type, 2)  # 如果未找到，默认为2
        logger.info(f"根据范式 '{args.paradigm_type}' 确定类别数为: {num_classes}")

        k_fold = StratifiedKFold(n_splits=4, shuffle=True, random_state=args.seed)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(k_fold.split(np.zeros(len(full_dataset)), full_dataset.y)):
            logger.info(f"--- K-Fold: {fold + 1}/4 ---")
            train_dataset = Subset(full_dataset, train_idx)
            val_dataset = Subset(full_dataset, val_idx)

            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

            model = CCRM_Full(
                eeg_n_chans=full_dataset.n_chans_eeg, eeg_n_times=full_dataset.n_times_eeg,
                emg_n_chans=full_dataset.n_chans_emg, emg_n_times=full_dataset.n_times_emg,
                num_classes=num_classes, decoder_seed_len=25
            ).to(args.device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

            best_accuracy = 0.0
            for epoch in range(args.epochs):
                train_metrics = train_one_epoch(model, train_loader, optimizer, args.device, epoch, args)
                val_metrics = evaluate(model, val_loader, args.device, args)
                scheduler.step()

                logger.info(f"Epoch {epoch + 1:02d} | Train Loss: {train_metrics['loss']:.4f} | "
                            f"Train Acc: {train_metrics['accuracy']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")

                if val_metrics['accuracy'] > best_accuracy:
                    best_accuracy = val_metrics['accuracy']
                    torch.save(model.state_dict(), os.path.join(save_dir, f's{subject}_fold{fold + 1}_best.pth'))

            # 记录当前折的最佳准确率
            fold_metrics.append({'accuracy': best_accuracy})

        subject_avg_acc = np.mean([m['accuracy'] for m in fold_metrics])
        subject_metrics[subject] = {'avg_accuracy': subject_avg_acc, 'folds': fold_metrics}
        logger.info(f"===== 受试者 {subject} 平均准确率: {subject_avg_acc:.4f} =====")

    # 计算并保存最终结果
    all_subjects_avg_acc = np.mean([v['avg_accuracy'] for v in subject_metrics.values()])
    logger.info(f"\n===== 所有受试者平均准确率: {all_subjects_avg_acc:.4f} =====")
    dict2jsonfile(subject_metrics, os.path.join(save_dir, f'result_{time_stamp}.json'))


if __name__ == '__main__':
    args = get_args_parser()
    main(args)