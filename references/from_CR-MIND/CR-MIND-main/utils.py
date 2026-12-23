import json
import logging
import os
import pickle
import matplotlib.pyplot as plt
import glob
from scipy.signal import butter, filtfilt

import mne
import numpy as np
import torch

from torch import nn
from torch.utils.data import TensorDataset

from config import EEGHEAL_DIR, JEONG2020_DIR


def load_jeong2020_data_to_mne(subject_id, session_id, paradigm_type, channel_type, emg_ref=False):
    # read raw data from brain vision file
    raw_data_file_name = f'{JEONG2020_DIR}subject{subject_id}/session{session_id}_sub{subject_id}_{paradigm_type}.vhdr'
    mne_raw = mne.io.read_raw_brainvision(vhdr_fname=raw_data_file_name,
                                          eog=['hEOG_L', 'hEOG_R', 'vEOG_U', 'vEOG_D'], scale=10e6)

    # exclude eog
    mne_raw.pick(['eeg'])

    # set emg channels: 'emg' channel type is not 'data' channel for mne, so pick by channel name directly
    emg_channels = ['EMG_1', 'EMG_2', 'EMG_3', 'EMG_4', 'EMG_5', 'EMG_6', 'EMG_ref']
    eeg_channels = ['Fp1', 'AF7', 'AF3', 'AFz', 'F7', 'F5', 'F3', 'F1', 'Fz', 'FT7',
                    'FC5', 'FC3', 'FC1', 'T7', 'C5', 'C3', 'C1', 'Cz', 'TP7', 'CP5',
                    'CP3', 'CP1', 'CPz', 'P7', 'P5', 'P3', 'P1', 'Pz', 'PO7', 'PO3',
                    'POz', 'Fp2', 'AF4', 'AF8', 'F2', 'F4', 'F6', 'F8', 'FC2', 'FC4',
                    'FC6', 'FT8', 'C2', 'C4', 'C6', 'T8', 'CP2', 'CP4', 'CP6', 'TP8',
                    'P2', 'P4', 'P6', 'P8', 'PO4', 'PO8', 'O1', 'Oz', 'O2', 'Iz']

    # select channel type
    if channel_type == 'eeg':
        mne_raw.pick(eeg_channels)
        assert len(mne_raw.info.ch_names) == len(eeg_channels)
    elif channel_type == 'emg':
        mne_raw.pick(emg_channels)
        assert len(mne_raw.info.ch_names) == len(emg_channels)
        # re reference emg_ref channel
        if emg_ref:
            mne_raw.set_eeg_reference(['EMG_ref'])
            mne_raw.drop_channels(['EMG_ref'])
    else:
        raise ValueError(f"channel_type {channel_type} is not supported.")

    # reset annotations for analysis
    annotations = mne_raw.annotations
    annot_onset = []
    annot_duration = []
    annot_description = []
    if 'reaching' in paradigm_type:
        for annot in annotations:
            if annot['description'] in ['Stimulus/S 11', 'Stimulus/S 21', 'Stimulus/S 31',
                                        'Stimulus/S 41', 'Stimulus/S 51', 'Stimulus/S 61']:
                annot_onset.append(annot['onset'])
                annot_duration.append(4.00000)
                annot_description.append(annot['description'])
        print("trial nums: ", len(annot_onset))
        assert len(annot_onset) == 300
    elif 'multigrasp' in paradigm_type:
        for annot in annotations:
            if annot['description'] in ['Stimulus/S 11', 'Stimulus/S 21', 'Stimulus/S 61']:
                annot_onset.append(annot['onset'])
                annot_duration.append(4.00000)
                annot_description.append(annot['description'])
        print("trial nums: ", len(annot_onset))
        # assert len(annot_onset) == 150
    else:
        for annot in annotations:
            if annot['description'] in ['Stimulus/S 91', 'Stimulus/S101']:
                annot_onset.append(annot['onset'])
                annot_duration.append(4.00000)
                annot_description.append(annot['description'])
        print("trial nums: ", len(annot_onset))
        # assert len(annot_onset) == 100
    mne_raw.set_annotations(mne.Annotations(onset=annot_onset, duration=annot_duration, description=annot_description))

    # preprocess! resample and band-pass filter
    mne_raw.load_data()
    if channel_type == 'eeg':
        # 42-49hz low filter similar with converted data
        mne_raw.filter(l_freq=None, h_freq=42, verbose='WARNING')
        # mne_raw.filter(l_freq=None, h_freq=50, method='iir', verbose='WARNING')
        # iir_params = mne.filter.construct_iir_filter(dict(ftype='cheby2', gpass=3, gstop=40),
        #                                              f_pass=42, f_stop=55, sfreq=2500, btype='low')
        # mne_raw.filter(l_freq=None, h_freq=None, method='iir', iir_params=iir_params, verbose='WARNING')
        mne_raw.resample(250)
    elif channel_type == 'emg':
        # re-filter emg 10~500hz (converted mat data is filtered by low 42-49hz)
        mne_raw.filter(l_freq=10, h_freq=500, verbose='WARNING')
        mne_raw.resample(1250)

    return mne_raw


def load_eegheal_data_to_mne(subject_id, session_id, run_id, paradigm_type, channel_type, for_plot=False):
    dir_name = f'{EEGHEAL_DIR}sub{subject_id}/'
    
    # 使用glob匹配带时间戳的文件名
    # 支持格式: paradigm_sub{id}_session{id}_run{id}[_timestamp].json
    pattern_base = f'{paradigm_type}_sub{subject_id}_session{session_id}_run{run_id}'
    
    # 查找匹配的文件（支持带或不带时间戳）
    config_files = glob.glob(dir_name + f'{pattern_base}*.json')
    eeg_data_files = glob.glob(dir_name + f'{pattern_base}*_eeg.npy')
    emg_data_files = glob.glob(dir_name + f'{pattern_base}*_emg.npy')
    
    # 确保找到文件
    if not config_files:
        raise FileNotFoundError(f"未找到配置文件: {dir_name}{pattern_base}*.json")
    if not eeg_data_files:
        raise FileNotFoundError(f"未找到EEG数据文件: {dir_name}{pattern_base}*_eeg.npy")
    if not emg_data_files:
        raise FileNotFoundError(f"未找到EMG数据文件: {dir_name}{pattern_base}*_emg.npy")
    
    # 使用第一个匹配的文件（如果有多个，取最新的）
    config_file = sorted(config_files)[-1]
    eeg_data_file = sorted(eeg_data_files)[-1]
    emg_data_file = sorted(emg_data_files)[-1]
    
    print(f"加载文件: {os.path.basename(config_file)}")

    with open(config_file, 'r') as file:
        config = json.load(file)

    # eeg raw data
    eeg_sample_rate = config['eeg_sample_rate']
    eeg_channel_names = config['eeg_channel_names']
    eeg_data = np.load(eeg_data_file).transpose()
    eeg_mne_raw = mne.io.RawArray(
        data=eeg_data if not for_plot else eeg_data / 10e5,
        info=mne.create_info(
            ch_names=eeg_channel_names,
            sfreq=eeg_sample_rate,
            ch_types='eeg'
        ),
    )
    eeg_mne_raw.add_reference_channels(ref_channels='FCz')
    # eeg_mne_raw.set_eeg_reference(ref_channels=['TP9', 'TP10'])
    # eeg_mne_raw.notch_filter(freqs=50)
    if for_plot:
        eeg_mne_raw.filter(l_freq=0.5, h_freq=100, verbose='WARNING')
    else:
        eeg_mne_raw.filter(l_freq=0.5, h_freq=42, verbose='WARNING')
        eeg_mne_raw.resample(250)

    # emg raw data
    emg_sample_rate = config['emg_sample_rate']
    emg_channel_num = config['emg_channel_num']
    emg_data = np.load(emg_data_file).transpose()
    emg_mne_raw = mne.io.RawArray(
        data=emg_data if not for_plot else emg_data / 10e6,
        info=mne.create_info(
            ch_names=emg_channel_num,
            sfreq=emg_sample_rate,
            ch_types='eeg')
    )
    emg_mne_raw.notch_filter(freqs=50)
    if for_plot:
        emg_mne_raw.filter(l_freq=10, h_freq=None, verbose='WARNING')
        emg_mne_raw.drop_channels(ch_names='4') # for channel '4' close to power source
    else:
        emg_mne_raw.filter(l_freq=10, h_freq=None, verbose='WARNING')

    # 读取并添加marker
    markers = config['makers']
    perform_time = config['perform_time']
    eeg_annot_onset = []
    emg_annot_onset = []
    annot_duration = []
    annot_description = []
    for mrk in markers:
        stage = mrk[2] // 100
        movement_index = mrk[2] % 100
        eeg_index = mrk[0]
        emg_index = mrk[1]
        if stage == 2:
            eeg_annot_onset.append(eeg_index / eeg_sample_rate)
            emg_annot_onset.append(emg_index / emg_sample_rate)
            annot_duration.append(perform_time)
            annot_description.append(movement_index)
    eeg_mne_raw.set_annotations(
        mne.Annotations(onset=eeg_annot_onset, duration=annot_duration, description=annot_description)
    )
    emg_mne_raw.set_annotations(
        mne.Annotations(onset=emg_annot_onset, duration=annot_duration, description=annot_description)
    )

    if channel_type == 'eeg':
        return eeg_mne_raw
    elif channel_type == 'emg':
        return emg_mne_raw


def prepare_dataset(modal_type, dataset, train_idx, test_idx):
    train_dataset = dataset[train_idx]
    test_dataset = dataset[test_idx]

    if modal_type == 'eeg':
        train_data, train_label = train_dataset
        test_data, test_label = test_dataset
        train_dataset = TensorDataset(torch.tensor(train_data, dtype=torch.float),
                                      torch.tensor(train_label, dtype=torch.long))
        test_dataset = TensorDataset(torch.tensor(test_data, dtype=torch.float),
                                     torch.tensor(test_label, dtype=torch.long))
    elif modal_type == 'emg':
        train_data, train_label = train_dataset
        test_data, test_label = test_dataset
        train_dataset = TensorDataset(torch.tensor(train_data, dtype=torch.float),
                                      torch.tensor(train_label, dtype=torch.long))
        test_dataset = TensorDataset(torch.tensor(test_data, dtype=torch.float),
                                     torch.tensor(test_label, dtype=torch.long))
    else:
        eeg_train_data, emg_train_data, train_label = train_dataset
        eeg_test_data, emg_test_data, test_label = test_dataset
        train_dataset = TensorDataset(torch.tensor(eeg_train_data, dtype=torch.float),
                                      torch.tensor(emg_train_data, dtype=torch.float),
                                      torch.tensor(train_label, dtype=torch.long))
        test_dataset = TensorDataset(torch.tensor(eeg_test_data, dtype=torch.float),
                                     torch.tensor(emg_test_data, dtype=torch.float),
                                     torch.tensor(test_label, dtype=torch.long))

    return train_dataset, test_dataset


def init_weight_bias(model):
    for module in model.modules():
        if hasattr(module, "weight"):
            if "BatchNorm" not in module.__class__.__name__:
                nn.init.xavier_uniform_(module.weight, gain=1)
            else:
                nn.init.constant_(module.weight, 1)
        if hasattr(module, "bias"):
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


def get_logger(save_result, save_dir, save_file):
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(fmt="%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    str_handler = logging.StreamHandler()
    str_handler.setFormatter(formatter)

    logger.addHandler(str_handler)

    if save_result:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        save_path = os.path.join(save_dir, save_file)
        file_handler = logging.FileHandler(str(save_path), mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_pickle(pickle_file_path):
    if os.path.exists(pickle_file_path):
        with open(pickle_file_path, 'rb') as file:
            print(f'loaded {pickle_file_path}.')
            return pickle.load(file)
    else:
        return None


def dump_pickle(pickle_file_path, dataset_from_mne):
    with open(pickle_file_path, "wb") as file:
        pickle.dump(dataset_from_mne, file)

def numpy_int64_obj(o):
    if isinstance(o, np.integer):  # 检查是否为 numpy 整数类型（包括int64等）
        return int(o)  # 将 numpy int 转换为 Python 的 int 类型
    elif isinstance(o, np.floating):  # 检查是否为 numpy 浮点数类型（包括float32, float64等）
        return float(o)  # 将 numpy float 转换为 Python 的 float 类型
    elif isinstance(o, torch.Tensor):  # 检查是否为 PyTorch Tensor 类型
        return o.tolist()  # 将 Tensor 转换为 list
    elif isinstance(o, np.ndarray):  # 检查是否为 numpy 数组类型
        return o.tolist()  # 将 numpy 数组转换为 list
    raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')

def dict2jsonfile(d, file_name, indent=4):
    with open(file_name, 'w', encoding='utf-8') as json_file:
        json.dump(d, json_file, indent=indent, ensure_ascii=False, default=numpy_int64_obj)


def visualize_reconstruction(real_data, resc_data):
    real_data = normalize_time_series(real_data)
    resc_data = normalize_time_series(resc_data)
    """
    可视化真实数据和重建数据的对比
    Args:
        real_data (tensor/np.ndarray): 真实数据，形状 (batch, 7, 5000)
        resc_data (tensor/np.ndarray): 重建数据，形状 (batch, 7, 5000)
    """
    # 提取第一个样本并转换为numpy
    if isinstance(real_data, torch.Tensor):
        original = real_data[0].cpu().numpy()
    else:
        original = real_data[0]

    if isinstance(resc_data, torch.Tensor):
        recon = resc_data[0].cpu().numpy()
    else:
        recon = resc_data[0]


    # 创建画布
    plt.figure(figsize=(15, 20))

    # 绘制每个通道的对比图
    for ch in range(8):
        # plt.subplot(7, 1, ch + 1)
        # plt.plot(original[ch], label='Original', alpha=0.8)
        # plt.plot(recon[ch], label='Reconstructed', alpha=0.6)
        # # plt.title(f"Channel {ch + 1}")
        # plt.title(f'Channel {ch + 1} - cor: {np.corrcoef(original[ch], recon[ch])[0, 1]:.2f}')
        # plt.xlabel("Time")
        # plt.ylabel("Amplitude")
        # plt.legend()
        plt.subplot(8, 1, ch + 1)

        # 确保是 NumPy 数组（如果是 PyTorch 张量，先转换）
        # target_np = target[ch].detach().cpu().numpy() if torch.is_tensor(target[ch]) else target[ch]
        # pred_np = pred[ch].detach().cpu().numpy() if torch.is_tensor(pred[ch]) else pred[ch]
        target_np = original[ch]
        pred_np = recon[ch]

        target_np = lowpass_filter(target_np, cutoff=40, fs=500)
        pred_np = lowpass_filter(pred_np, cutoff=40, fs=500)

        plt.plot(target_np, label='true', alpha=0.8)
        # plt.plot(pred_np, label='recon', alpha=0.6)

        # 计算 CC（相关系数）
        cc = np.corrcoef(target_np, pred_np)[0, 1]

        # 计算 MSE（均方误差）
        mse = np.mean((target_np - pred_np) ** 2)

        # 计算 SNR（信噪比，单位 dB）
        signal_power = np.mean(target_np ** 2)  # 信号功率
        noise_power = np.mean((target_np - pred_np) ** 2)  # 噪声功率
        snr = 10 * np.log10(signal_power / (noise_power + 1e-10))  # 避免除以 0

        # 计算 R²（决定系数）
        ss_res = np.sum((target_np - pred_np)  ** 2)  # 残差平方和
        ss_tot = np.sum((target_np - np.mean(target_np))  ** 2)  # 总平方和
        r2 = 1 - (ss_res / (ss_tot + 1e-10))  # 避免除零

        # 在标题中显示 CC、MSE 和 SNR
        plt.title(f'ch {ch + 1} - CC: {cc:.2f} | MSE: {mse:.4f} | SNR: {snr:.2f} dB | R²: {r2:.2f}')
        plt.legend()


    # for ch in range(7):
    #     # 处理数据
    #     target_np = original[ch]
    #     pred_np = recon[ch]
    #
    #     # 应用滤波
    #     target_filtered = lowpass_filter(target_np, cutoff=40, fs=500)
    #     pred_filtered = lowpass_filter(pred_np, cutoff=40, fs=500)
    #
    #     # 计算指标
    #     cc = np.corrcoef(target_filtered, pred_filtered)[0, 1]
    #     mse = np.mean((target_filtered - pred_filtered)  **  2)
    #     snr = 10 * np.log10(np.mean(target_filtered ** 2) / (np.mean((target_filtered - pred_filtered)
    #                                                             ** 2) + 1e-10))
    #     r2 = 1 - (np.sum((target_filtered - pred_filtered) ** 2) / (
    #         np.sum((target_filtered - np.mean(target_filtered)) ** 2) + 1e-10))
    #
    #     # 绘制真实信号（上方子图）
    #     plt.subplot(14, 1, 2 * ch + 1)  # 第 1,3,5...13 行
    #     plt.plot(target_filtered, color='#1f77b4', alpha=0.9, label='Original')
    #     plt.ylabel('Amplitude', fontsize=9)
    #     plt.title(f'Channel {ch + 1} - Original Signal', fontsize=10, pad=12)
    #     plt.xticks([])  # 隐藏x轴刻度（除最后一个通道）
    #     plt.legend(loc='upper right', fontsize=8)
    #
    #     # 绘制重建信号（下方子图）
    #     plt.subplot(14, 1, 2 * ch + 2)  # 第 2,4,6...14 行
    #     plt.plot(pred_filtered, color='#ff7f0e', alpha=0.8, label='Reconstructed')
    #     plt.ylabel('Amplitude', fontsize=9)
    #     plt.title(f'Reconstructed (CC: {cc:.2f}, MSE: {mse:.2e}, SNR: {snr:.1f} dB, R²: {r2:.2f})',
    #               fontsize=9, pad=12)
    #
    #     # 仅在最下方显示x轴标签
    #     if ch == 6:
    #         plt.xlabel('Time', fontsize=10)
    #     else:
    #         plt.xticks([])
    #
    #     plt.legend(loc='upper right', fontsize=8)


    plt.tight_layout()
    plt.show()

def visualize_reconstruction_div(real_data, resc_data):
    real_data = normalize_time_series(real_data)
    resc_data = normalize_time_series(resc_data)
    """
    可视化真实数据和重建数据的对比
    Args:
        real_data (tensor/np.ndarray): 真实数据，形状 (batch, 7, 5000)
        resc_data (tensor/np.ndarray): 重建数据，形状 (batch, 7, 5000)
    """
    # 提取第一个样本并转换为numpy
    if isinstance(real_data, torch.Tensor):
        original = real_data[0].cpu().numpy()
    else:
        original = real_data[0]

    if isinstance(resc_data, torch.Tensor):
        recon = resc_data[0].cpu().numpy()
    else:
        recon = resc_data[0]

    # 创建画布
    plt.figure(figsize=(15, 20))

    # 设置偏移量
    offset = 1.0  # 可以根据需要调整偏移量的大小

    # 绘制每个通道的对比图
    for ch in range(7):
        plt.subplot(7, 1, ch + 1)
        plt.plot(original[ch], label='Original', alpha=0.8)
        plt.plot(recon[ch] + offset, label='Reconstructed', alpha=0.6)  # 重建信号加上偏移量
        plt.title(f"Channel {ch + 1}")
        plt.xlabel("Time")
        plt.ylabel("Amplitude")
        plt.legend()

    plt.tight_layout()
    plt.show()


def visualize_emg_overlay(real_emg, fake_emg, sample_idx=0, save_path=None):
    """
    叠加显示原始EMG（实线）与生成EMG（虚线）对比
    """
    # 数据转换
    real_np = real_emg[sample_idx].cpu().detach().numpy()
    fake_np = fake_emg[sample_idx].cpu().detach().numpy()

    # 创建画布
    fig, ax = plt.subplots(figsize=(20, 6))

    # 公共参数
    time = np.arange(real_np.shape[1]) / 100  # 时间轴(秒)
    colors = plt.cm.tab10(np.linspace(0, 1, 7))  # 7通道颜色
    offset = 150  # 通道间距
    xlim = (0, 5)  # 显示前5秒

    # ===== 叠加绘制真实（实线）与生成（虚线）信号 =====
    for ch in range(7):
        # 真实信号（实线）
        ax.plot(time, real_np[ch] + ch * offset,
                color=colors[ch],
                linestyle='-',
                linewidth=1.2,
                alpha=0.8)
        # 生成信号（虚线）
        ax.plot(time, fake_np[ch] + ch * offset,
                color=colors[ch],
                linestyle='--',
                linewidth=1.2,
                alpha=0.8)

    # ===== 图形装饰 =====
    ax.set_title(f"EMG Signal Overlay: Real (Solid) vs Fake (Dashed) [Sample #{sample_idx}]",
                 fontsize=16, pad=15)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylim(-offset, 7 * offset)
    ax.set_yticks([])  # 隐藏Y轴刻度
    ax.grid(True, alpha=0.3)
    plt.xlim(xlim)

    # ===== 添加通道标签与图例 =====
    # 右侧通道标签
    for ch in range(7):
        ax.text(xlim[1] + 0.1, ch * offset, f'Ch{ch + 1}',
                color=colors[ch],
                va='center',
                fontsize=10)

    # 自定义图例（实线/虚线说明）
    import matplotlib.lines as mlines
    real_line = mlines.Line2D([], [], color='black', linestyle='-', label='Real')
    fake_line = mlines.Line2D([], [], color='black', linestyle='--', label='Fake')
    ax.legend(handles=[real_line, fake_line],
              loc='upper left',
              bbox_to_anchor=(1.02, 1),
              frameon=False)

    # 保存或显示
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def normalize_time_series(x):
    """
    Input shape: (batch, 7, 5000)
    Output shape: (batch, 7, 5000)
    """
    # 计算每个通道的均值和方差（保持通道独立性）
    mean_vals = x.mean(dim=2, keepdim=True)  # shape: (batch, 7, 1)
    var_vals = x.var(dim=2, keepdim=True)    # shape: (batch, 7, 1)

    # 防止除零（添加epsilon）
    epsilon = 1e-8
    standardized = (x - mean_vals) / (var_vals.sqrt() + epsilon)
    return standardized

def batch_mean_snr(clean_signal: torch.Tensor,
                   generated_signal: torch.Tensor,
                   eps: float = 1e-8) -> torch.Tensor:
    """
    计算批量时间序列的平均 SNR（单位：dB）

    参数:
        clean_signal:     原始信号，形状 [batch, channels, time]
        generated_signal: 生成信号（含噪），形状 [batch, channels, time]
        eps:              防止除零的小常数

    返回:
        SNR 张量，形状 [batch] （每个样本的平均 SNR）
    """
    # 计算噪声
    noise = generated_signal - clean_signal

    # 计算每个通道的功率
    signal_power = torch.sum(clean_signal  ** 2, dim = 2)  # [batch, channels]
    noise_power = torch.sum(noise  ** 2, dim = 2)  # [batch, channels]

    # 计算每个通道的 SNR
    snr_per_channel = 10 * torch.log10(signal_power / (noise_power + eps))

    # 对通道维度取平均
    snr_mean = torch.mean(snr_per_channel, dim=1)  # [batch]

    return snr_mean

def lowpass_filter(signal, cutoff=2, fs=1000, order=2):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, signal)  # 双向滤波避免相位偏移


def torch_lowpass(x, cutoff=30, fs=500):
    """
    PyTorch实现的FFT低通滤波器
    """
    n = x.shape[-1]
    f = torch.fft.rfftfreq(n, d=1./fs)
    fft = torch.fft.rfft(x)
    fft[f > cutoff] = 0  # 简单截断
    return torch.fft.irfft(fft, n=n)


def batch_lowpass_filter(signal, cutoff=2, fs=1000, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    filtered_signal = np.zeros_like(signal)
    for b in range(signal.shape[0]):
        for c in range(signal.shape[1]):
            filtered_signal[b, c, :] = filtfilt(b, a, signal[b, c, :])
    return filtered_signal