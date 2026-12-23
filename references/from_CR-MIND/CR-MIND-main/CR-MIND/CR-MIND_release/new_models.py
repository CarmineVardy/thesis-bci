import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# 步骤 1: 基础模块 (TemporalConv1DBlock, SpatialConvBlock) - 无改动
# -----------------------------------------------------------------------------
class TemporalConv1DBlock(nn.Module):
    def __init__(self, n_in_channel: int, n_layer: int, n_out_channels: list, conv_kernel_sizes: list,
                 pool_kernel_sizes: list, p_dropouts: list, activation: str):
        super().__init__()
        for name, arg in [("n_out_channels", n_out_channels), ("conv_kernel_sizes", conv_kernel_sizes),
                          ("pool_kernel_sizes", pool_kernel_sizes), ("p_dropouts", p_dropouts)]:
            if not isinstance(arg, list) or len(arg) != n_layer: raise ValueError(
                f"参数 '{name}' 应为长度是 {n_layer} 的列表")
        all_channels = [n_in_channel] + n_out_channels
        Activation = nn.ReLU if activation == 'relu' else nn.ELU
        self.conv_layers = nn.ModuleList([nn.Sequential(
            nn.Conv1d(all_channels[i], all_channels[i + 1], conv_kernel_sizes[i]), nn.BatchNorm1d(all_channels[i + 1]),
            Activation(), nn.MaxPool1d(pool_kernel_sizes[i]), nn.Dropout(p=p_dropouts[i])) for i in range(n_layer)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.conv_layers: x = layer(x)
        return x


class SpatialConvBlock(nn.Module):
    def __init__(self, n_in_channel: int, n_layer: int, n_out_channels: list, conv_kernel_lengths: list,
                 pool_kernel_lengths: list, p_dropouts: list, activation: str):
        super().__init__()
        for name, arg in [("n_out_channels", n_out_channels), ("conv_kernel_lengths", conv_kernel_lengths),
                          ("pool_kernel_lengths", pool_kernel_lengths), ("p_dropouts", p_dropouts)]:
            if not isinstance(arg, list) or len(arg) != n_layer: raise ValueError(
                f"参数 '{name}' 应为长度是 {n_layer} 的列表")
        all_channels = [n_in_channel] + n_out_channels
        Activation = nn.ReLU if activation == 'relu' else nn.ELU
        self.conv_layers = nn.ModuleList([nn.Sequential(
            nn.Conv2d(all_channels[i], all_channels[i + 1], (1, conv_kernel_lengths[i])),
            nn.BatchNorm2d(all_channels[i + 1]), Activation(), nn.MaxPool2d(kernel_size=(1, pool_kernel_lengths[i])),
            nn.Dropout(p=p_dropouts[i])) for i in range(n_layer)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        for layer in self.conv_layers: x = layer(x)
        batch_size, n_filters, n_chans_orig, t_reduced = x.shape
        x = x.permute(0, 2, 1, 3).reshape(batch_size, n_chans_orig, n_filters * t_reduced)
        return x


# -----------------------------------------------------------------------------
# 步骤 2: 编码器模块 (EEGEncoder, EMGEncoder) - 无改动
# -----------------------------------------------------------------------------
class EEGEncoder(nn.Module):
    def __init__(self, n_chans: int, n_times: int):
        super().__init__()
        temporal_cfg = {"n_in_channel": n_chans, "n_layer": 2, "n_out_channels": [32, 64], "conv_kernel_sizes": [8, 8],
                        "pool_kernel_sizes": [4, 4], "p_dropouts": [0.25, 0.25], "activation": 'elu'}
        spatial_cfg = {'n_in_channel': 1, 'n_layer': 2, 'n_out_channels': [2, 4], 'conv_kernel_lengths': [4, 4],
                       'pool_kernel_lengths': [8, 8], 'p_dropouts': [0.5, 0.5], 'activation': 'elu'}
        self.temporal_block = TemporalConv1DBlock(**temporal_cfg)
        self.spatial_block = SpatialConvBlock(**spatial_cfg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.temporal_block(x), self.spatial_block(x)


class EMGEncoder(nn.Module):
    def __init__(self, n_chans: int, n_times: int):
        super().__init__()
        temporal_cfg = {'n_in_channel': n_chans, 'n_layer': 3, 'n_out_channels': [64, 64, 64],
                        'conv_kernel_sizes': [3, 3, 3], 'pool_kernel_sizes': [4, 4, 4],
                        'p_dropouts': [0.25, 0.25, 0.25], 'activation': 'relu'}
        spatial_cfg = {'n_in_channel': 1, 'n_layer': 2, 'n_out_channels': [2, 4], 'conv_kernel_lengths': [2, 4],
                       'pool_kernel_lengths': [8, 16], 'p_dropouts': [0.5, 0.5], 'activation': 'relu'}
        self.temporal_block = TemporalConv1DBlock(**temporal_cfg)
        self.spatial_block = SpatialConvBlock(**spatial_cfg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.temporal_block(x), self.spatial_block(x)


# -----------------------------------------------------------------------------
# 步骤 3: 核心功能模块 - 修正 AdvancedEMGDecoder
# -----------------------------------------------------------------------------
class ProjectionHead(nn.Module):
    def __init__(self, embedding_dim: int, projection_dim: int = 256):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(embedding_dim, projection_dim * 2), nn.GELU(),
                                        nn.Linear(projection_dim * 2, projection_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1):
        super().__init__()
        self.block = nn.Sequential(nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride, padding),
                                   nn.BatchNorm1d(out_channels), nn.LeakyReLU(0.2, inplace=True))

    def forward(self, x):
        return self.block(x)


class AdvancedEMGDecoder(nn.Module):
    """从EEG特征重建EMG信号的解码器。"""

    def __init__(self, latent_dim: int, emg_channels: int, emg_times: int, seed_len: int):
        super().__init__()
        self.seed_dim = 512
        self.seed_len = seed_len
        self.seeder = nn.Linear(latent_dim, self.seed_dim * self.seed_len)
        self.emg_times = emg_times

        up_channels = [256, 128, 64, 32]
        self.upsamplers = nn.ModuleList()
        current_channels = self.seed_dim
        for out_ch in up_channels:
            self.upsamplers.append(UpsampleBlock(current_channels, out_ch))
            current_channels = out_ch

        final_upsample_len = self.seed_len * (2 ** len(up_channels))

        final_stride_float = emg_times / final_upsample_len
        if not final_stride_float.is_integer():
            raise ValueError(
                f"解码器配置无法精确重建长度 {emg_times}。当前基础长度为 {final_upsample_len}。请调整 seed_len 或上采样层数。")
        final_stride = int(final_stride_float)

        self.final_layer = nn.Sequential(
            nn.ConvTranspose1d(current_channels, emg_channels,
                               kernel_size=int(final_stride * 2),
                               stride=final_stride,
                               padding=int(final_stride // 2)),
            nn.Tanh()
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.seeder(z)
        x = x.view(x.size(0), self.seed_dim, self.seed_len)
        for upsampler in self.upsamplers:
            x = upsampler(x)
        reconstructed_emg = self.final_layer(x)
        return reconstructed_emg[:, :, :self.emg_times]


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, n_head, d_ffn=256, dropout=0.1):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ffn, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, query, key, value):
        attn_output, _ = self.cross_attention(query, key, value)
        x = self.norm1(query + self.dropout1(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        return x


# -----------------------------------------------------------------------------
# 步骤 4: 最终的完整模型 - 修正
# -----------------------------------------------------------------------------
class CCRM_Full(nn.Module):
    """整合了所有模块的完整CCRMIND框架。"""

    def __init__(self, eeg_n_chans, eeg_n_times, emg_n_chans, emg_n_times,
                 num_classes, projection_dim=768, d_model=64, n_head=8, decoder_seed_len=25):  # 修改默认值或传入新值
        super().__init__()
        self.eeg_encoder = EEGEncoder(n_chans=eeg_n_chans, n_times=eeg_n_times)
        self.emg_encoder = EMGEncoder(n_chans=emg_n_chans, n_times=emg_n_times)

        with torch.no_grad():
            dummy_eeg = torch.ones(1, eeg_n_chans, eeg_n_times)
            eeg_t_feat, eeg_s_feat = self.eeg_encoder(dummy_eeg)
            eeg_emb_dim = eeg_t_feat.flatten(1).shape[1] + eeg_s_feat.flatten(1).shape[1]
            dummy_emg = torch.ones(1, emg_n_chans, emg_n_times)
            emg_t_feat, emg_s_feat = self.emg_encoder(dummy_emg)
            emg_emb_dim = emg_t_feat.flatten(1).shape[1] + emg_s_feat.flatten(1).shape[1]

        self.eeg_projection = ProjectionHead(eeg_emb_dim, projection_dim)
        self.emg_projection = ProjectionHead(emg_emb_dim, projection_dim)
        self.decoder = AdvancedEMGDecoder(
            latent_dim=eeg_emb_dim,
            emg_channels=emg_n_chans,
            emg_times=emg_n_times,
            seed_len=decoder_seed_len  # 使用参数
        )
        self.proj_eeg_t = nn.Linear(eeg_t_feat.shape[1], d_model)
        self.proj_eeg_s = nn.Linear(eeg_s_feat.shape[1], d_model)
        self.proj_emg_t = nn.Linear(emg_t_feat.shape[1], d_model)
        self.proj_emg_s = nn.Linear(emg_s_feat.shape[1], d_model)
        self.fusion_t = CrossAttentionLayer(d_model, n_head)
        self.fusion_s = CrossAttentionLayer(d_model, n_head)

        with torch.no_grad():
            fused_dim = self._get_fused_dim(dummy_eeg, dummy_emg)
        self.classifier = nn.Sequential(nn.Linear(fused_dim, 512), nn.GELU(), nn.Dropout(0.5),
                                        nn.Linear(512, num_classes))

    def _get_fused_dim(self, x_eeg, x_emg):
        eeg_t_feat, eeg_s_feat = self.eeg_encoder(x_eeg)
        emg_t_feat, emg_s_feat = self.emg_encoder(x_emg)
        eeg_t_proj = self.proj_eeg_t(eeg_t_feat.transpose(1, 2))
        eeg_s_proj = self.proj_eeg_s(eeg_s_feat.transpose(1, 2))
        emg_t_proj = self.proj_emg_t(emg_t_feat.transpose(1, 2))
        emg_s_proj = self.proj_emg_s(emg_s_feat.transpose(1, 2))
        fused_eeg_t = self.fusion_t(eeg_t_proj, emg_t_proj, emg_t_proj)
        fused_eeg_s = self.fusion_s(eeg_s_proj, emg_s_proj, emg_s_proj)
        fused_emg_t = self.fusion_t(emg_t_proj, eeg_t_proj, eeg_t_proj)
        fused_emg_s = self.fusion_s(emg_s_proj, eeg_s_proj, eeg_s_proj)
        all_fused = torch.cat(
            [fused_eeg_t.flatten(1), fused_eeg_s.flatten(1), fused_emg_t.flatten(1), fused_emg_s.flatten(1)], dim=1)
        return all_fused.shape[1]

    def forward(self, x_eeg, x_emg, verbose=False):
        if verbose:
            print("--- 初始输入 ---")
            print(f"  [EEG 输入 x_eeg]: {x_eeg.shape}")
            print(f"  [EMG 输入 x_emg]: {x_emg.shape}\n")

        # 1. 编码
        eeg_t_feat, eeg_s_feat = self.eeg_encoder(x_eeg)
        emg_t_feat, emg_s_feat = self.emg_encoder(x_emg)
        if verbose:
            print("--- 1. 编码阶段 ---")
            print(f"  [EEG 时间特征 eeg_t_feat]: {eeg_t_feat.shape}")
            print(f"  [EEG 空间特征 eeg_s_feat]: {eeg_s_feat.shape}")
            print(f"  [EMG 时间特征 emg_t_feat]: {emg_t_feat.shape}")
            print(f"  [EMG 空间特征 emg_s_feat]: {emg_s_feat.shape}\n")

        # --- 分支 1: 对比学习 ---
        eeg_emb = torch.cat([eeg_t_feat.flatten(1), eeg_s_feat.flatten(1)], dim=1)
        emg_emb = torch.cat([emg_t_feat.flatten(1), emg_s_feat.flatten(1)], dim=1)
        z_eeg = self.eeg_projection(eeg_emb)
        z_emg = self.emg_projection(emg_emb)
        if verbose:
            print("--- 2. 对比学习分支 ---")
            print(f"  [拼接后 EEG 特征 eeg_emb]: {eeg_emb.shape}")
            print(f"  [投影后 EEG 特征 z_eeg]: {z_eeg.shape}")
            print(f"  [拼接后 EMG 特征 emg_emb]: {emg_emb.shape}")
            print(f"  [投影后 EMG 特征 z_emg]: {z_emg.shape}\n")

        # --- 分支 2: 重建 ---
        reconstructed_emg = self.decoder(eeg_emb)
        if verbose:
            print("--- 3. 重建分支 ---")
            print(f"  [输入解码器特征 eeg_emb]: {eeg_emb.shape}")
            print(f"  [重建后 EMG 信号 reconstructed_emg]: {reconstructed_emg.shape}\n")

        # --- 分支 3: 融合与分类 ---
        # a. 重塑特征图以适应Transformer: [B, C, T] -> [B, T, C]
        eeg_t_seq = eeg_t_feat.transpose(1, 2)
        eeg_s_seq = eeg_s_feat.transpose(1, 2)
        emg_t_seq = emg_t_feat.transpose(1, 2)
        emg_s_seq = emg_s_feat.transpose(1, 2)

        # b. 统一特征维度
        eeg_t_proj = self.proj_eeg_t(eeg_t_seq)
        eeg_s_proj = self.proj_eeg_s(eeg_s_seq)
        emg_t_proj = self.proj_emg_t(emg_t_seq)
        emg_s_proj = self.proj_emg_s(emg_s_seq)
        if verbose:
            print("--- 4. 融合与分类分支 ---")
            print("  a. 重塑并投影到 d_model=64")
            print(f"    [EEG 时间序列 eeg_t_proj]: {eeg_t_proj.shape}")
            print(f"    [EEG 空间序列 eeg_s_proj]: {eeg_s_proj.shape}")
            print(f"    [EMG 时间序列 emg_s_proj]: {emg_t_proj.shape}")
            print(f"    [EEG 空间序列 emg_s_proj]: {emg_s_proj.shape}")

        # c. 双路径交叉注意力融合
        fused_eeg_t = self.fusion_t(query=eeg_t_proj, key=emg_t_proj, value=emg_t_proj)
        fused_eeg_s = self.fusion_s(query=eeg_s_proj, key=emg_s_proj, value=emg_s_proj)
        fused_emg_t = self.fusion_t(query=emg_t_proj, key=eeg_t_proj, value=eeg_t_proj)
        fused_emg_s = self.fusion_s(query=emg_s_proj, key=eeg_s_proj, value=eeg_s_proj)
        if verbose:
            print("  b. 交叉注意力融合后 (形状不变)")
            print(f"    [融合后 EEG 时间特征 fused_eeg_t]: {fused_eeg_t.shape}")
            print(f"    [融合后 EEG 空间特征 fused_eeg_s]: {fused_eeg_s.shape}")
            print(f"    [融合后 EMG 时间特征 fused_emg_t]: {fused_emg_t.shape}")
            print(f"    [融合后 EMG 空间特征 fused_emg_s]: {fused_emg_s.shape}")

        # d. 拼接所有融合后的特征并分类
        all_fused_features = torch.cat([
            fused_eeg_t.flatten(1), fused_eeg_s.flatten(1),
            fused_emg_t.flatten(1), fused_emg_s.flatten(1)
        ], dim=1)
        logits = self.classifier(all_fused_features)
        if verbose:
            print("  c. 最终拼接与分类")
            print(f"    [拼接后送入分类器 all_fused_features]: {all_fused_features.shape}")
            print(f"    [最终分类输出 logits]: {logits.shape}\n")

        return z_eeg, z_emg, reconstructed_emg, logits


# -----------------------------------------------------------------------------
# 步骤 5: 损失函数 - 无改动
# -----------------------------------------------------------------------------
def info_nce_loss(z_i, z_j, temperature=0.1):
    z_i = F.normalize(z_i, p=2, dim=1);
    z_j = F.normalize(z_j, p=2, dim=1)
    similarity_matrix = torch.matmul(z_i, z_j.T) / temperature
    labels = torch.arange(similarity_matrix.shape[0], device=z_i.device)
    loss_i = F.cross_entropy(similarity_matrix, labels)
    loss_j = F.cross_entropy(similarity_matrix.T, labels)
    return (loss_i + loss_j) / 2


def stft_loss(y_true, y_pred, n_fft=1024, hop_length=256, win_length=1024):
    y_true_flat = y_true.view(-1, y_true.size(-1));
    y_pred_flat = y_pred.view(-1, y_pred.size(-1))
    stft_true = torch.stft(y_true_flat, n_fft, hop_length, win_length, return_complex=True)
    stft_pred = torch.stft(y_pred_flat, n_fft, hop_length, win_length, return_complex=True)
    loss = F.l1_loss(torch.abs(stft_pred), torch.abs(stft_true))
    return loss


# -----------------------------------------------------------------------------
# 步骤 6: 主函数示例 - 修正
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    BATCH_SIZE, EEG_CHANS, EEG_TIMES = 16, 64, 2000
    EMG_CHANS, EMG_TIMES = 8, 2000
    NUM_CLASSES = 6

    print("--- 正在实例化完整模型 ---")
    model = CCRM_Full(
        eeg_n_chans=EEG_CHANS, eeg_n_times=EEG_TIMES,
        emg_n_chans=EMG_CHANS, emg_n_times=EMG_TIMES,
        num_classes=NUM_CLASSES,
        decoder_seed_len=25# 传入我们计算好的、能够整除的seed_len
    )
    print("模型实例化成功！\n")

    eeg_input = torch.randn(BATCH_SIZE, EEG_CHANS, EEG_TIMES)
    emg_input = torch.randn(BATCH_SIZE, EMG_CHANS, EMG_TIMES)
    ground_truth_labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))


    z_eeg, z_emg, reconstructed_emg, logits = model(eeg_input, emg_input,verbose=True)

    print("--- 模型输出形状 ---")
    print(f"对比学习 EEG 特征 (z_eeg): {z_eeg.shape}")
    print(f"对比学习 EMG 特征 (z_emg): {z_emg.shape}")
    print(f"重建的 EMG 信号: {reconstructed_emg.shape}")
    print(f"分类预测 Logits: {logits.shape}\n")

    alpha, gamma, beta = 0.5, 1.0, 0.5
    loss_i = info_nce_loss(z_eeg, z_emg)
    loss_r = F.mse_loss(reconstructed_emg, emg_input) + beta * stft_loss(emg_input, reconstructed_emg)
    loss_c = F.cross_entropy(logits, ground_truth_labels)
    total_loss = gamma * loss_c + loss_i + alpha * loss_r

    print("--- 损失计算 ---")
    print(f"分类损失 (Lc): {loss_c.item():.4f}")
    print(f"对比损失 (Li): {loss_i.item():.4f}")
    print(f"重建损失 (Lr): {loss_r.item():.4f}")
    print(f"总损失 (Total Loss): {total_loss.item():.4f}")

    print("\n完整的前向传播和损失计算流程演示完毕。")