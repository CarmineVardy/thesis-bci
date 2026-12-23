import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from utils import normalize_time_series, batch_lowpass_filter, lowpass_filter,torch_lowpass


class SharedProcessor(nn.Module):
    """共享特征处理器"""

    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.25)
        )

    def forward(self, x):
        return self.projection(x)  # [B,512]


class ChannelDecoder_linear(nn.Module):
    """单个通道解码器"""

    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 2000),
            nn.GELU(),
            nn.Linear(2000, 1000),
        )

    def forward(self, x):
        return self.decoder(x)  # [B,2000]

class ChannelDecoder_conv(nn.Module):
    """修复后的反卷积解码器"""

    def __init__(self):
        super().__init__()
        # 2000
        self.decoder = nn.Sequential(
            nn.Linear(512, 512),
            nn.Dropout(0.5),  # 全连接层后添加高比例Dropout
            nn.Unflatten(dim=1, unflattened_size=(512, 1)),  # [B,512,1]

            # 反卷积层逐步上采样
            nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=1),  # [B,256,2]
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout1d(0.25),  # 通道维度随机丢弃整个特征图

            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),  # [B,128,4]
            nn.GELU(),
            nn.BatchNorm1d(128),
            nn.Dropout1d(0.25),

            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),  # [B,64,8]
            nn.GELU(),
            nn.BatchNorm1d(64),
            nn.Dropout1d(0.25),

            # 大跨度上采样使用较低比例Dropout
            nn.ConvTranspose1d(64, 32, kernel_size=25, stride=25),  # [B,32,200]
            nn.GELU(),
            nn.Dropout1d(0.15),  # 降低丢弃概率

            nn.ConvTranspose1d(32, 16, kernel_size=10, stride=10),  # [B,16,2000]
            nn.GELU(),
            nn.Dropout1d(0.15),

            # 最终通道调整（输出层附近不添加Dropout）
            nn.Conv1d(16, 1, kernel_size=3, padding=1),  # [B,1,2000]
            nn.Flatten(start_dim=1)  # [B,2000]
        )

        # 5000
        # self.decoder = nn.Sequential(
        #     nn.Linear(512, 512),
        #     nn.Dropout(0.5),
        #     nn.Unflatten(dim=1, unflattened_size=(512, 1)),  # [B,512,1]
        
        #     nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=1),  # [B,256,2]
        #     nn.GELU(),
        #     nn.BatchNorm1d(256),
        #     nn.Dropout1d(0.25),
        
        #     nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),  # [B,128,4]
        #     nn.GELU(),
        #     nn.BatchNorm1d(128),
        #     nn.Dropout1d(0.25),
        
        #     nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),  # [B,64,8]
        #     nn.GELU(),
        #     nn.BatchNorm1d(64),
        #     nn.Dropout1d(0.25),
        
        #     nn.ConvTranspose1d(64, 32, kernel_size=25, stride=25),  # [B,32,200]
        #     nn.GELU(),
        #     nn.Dropout1d(0.15),
        
        #     nn.ConvTranspose1d(32, 16, kernel_size=25, stride=25),  # [B,16,5000]
        #     nn.GELU(),
        #     nn.Dropout1d(0.15),
        
        #     nn.Conv1d(16, 1, kernel_size=3, padding=1),  # [B,1,5000]
        #     nn.Flatten(start_dim=1)
        # )
        # 1000
        # self.decoder = nn.Sequential(
        #     nn.Linear(512, 512),
        #     nn.Dropout(0.5),
        #     nn.Unflatten(dim=1, unflattened_size=(512, 1)),  # [B,512,1]
        #
        #     nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=1),  # [B,256,2]
        #     nn.GELU(),
        #     nn.BatchNorm1d(256),
        #     nn.Dropout1d(0.25),
        #
        #     nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),  # [B,128,4]
        #     nn.GELU(),
        #     nn.BatchNorm1d(128),
        #     nn.Dropout1d(0.25),
        #
        #     nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),  # [B,64,8]
        #     nn.GELU(),
        #     nn.BatchNorm1d(64),
        #     nn.Dropout1d(0.25),
        #
        #     nn.ConvTranspose1d(64, 32, kernel_size=25, stride=25),  # [B,32,200]
        #     nn.GELU(),
        #     nn.Dropout1d(0.15),
        #
        #     nn.ConvTranspose1d(32, 16, kernel_size=5, stride=5),  # [B,16,1000] (200 * 5 = 1000)
        #     nn.GELU(),
        #     nn.Dropout1d(0.15),
        #
        #     nn.Conv1d(16, 1, kernel_size=3, padding=1),  # [B,1,1000]
        #     nn.Flatten(start_dim=1)  # [B, 1000]
        # )

    def forward(self, x):
        return self.decoder(x)


class MultiChannelDecoder(nn.Module):
    """多通道独立解码系统"""

    def __init__(self, num_channels=8):
        super().__init__()
        self.shared_processor = SharedProcessor()
        self.decoders = nn.ModuleList([ChannelDecoder_conv() for _ in range(num_channels)])

    def forward(self, x):
        processed_feat = self.shared_processor(x)  # [B,512]
        outputs = []
        for decoder in self.decoders:
            ch_output = decoder(processed_feat)  # [B,2000]
            outputs.append(ch_output.unsqueeze(1))  # [B,1,2000]
        return torch.cat(outputs, dim=1)  # [B,8,2000]


class MultiChannelDecoder_1(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=1024, num_channels=8, output_dim=2000):
        super().__init__()
        self.num_channels = num_channels
        self.output_dim = output_dim

        # 先扩展维度，再降维到 7*5000
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, num_channels * output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Args:
            x: [B, 2048]
        Returns:
            output: [B, 7, 5000]
        """
        hidden = self.relu(self.linear1(x))  # [B, hidden_dim]
        out = self.linear2(hidden)  # [B, 7*5000]
        return out.view(-1, self.num_channels, self.output_dim)  # [B, 7, 5000]

class MultiChannelDecoder_2(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=512, num_channels=8, output_dim=2000):
        super().__init__()
        self.num_channels = num_channels
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim  # 新增：确保 hidden_dim 是类属性

        # Step 1: 用 Linear 将 [B, 2048] -> [B, hidden_dim*7]
        self.linear = nn.Linear(input_dim, hidden_dim * num_channels)

        # Step 2: 定义反卷积层
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose1d(
                in_channels=num_channels,
                out_channels=num_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),  # 在这里直接实例化 ReLU
            nn.ConvTranspose1d(
                in_channels=num_channels,
                out_channels=num_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),  # 在这里直接实例化 ReLU
            nn.Conv1d(  # 最后一层调整长度
                in_channels=num_channels,
                out_channels=num_channels,
                kernel_size=3,
                padding=1,
            )
        )

    def forward(self, x):
        # Step 1: Linear + reshape
        x = self.linear(x)  # [B, hidden_dim * 7]
        x = x.view(-1, self.num_channels, self.hidden_dim)  # [B, 7, hidden_dim]

        # Step 2: 反卷积上采样
        x = self.deconv_layers(x)  # [B, 7, ~5000]

        # Step 3: 长度对齐
        if x.size(-1) < self.output_dim:
            x = nn.functional.interpolate(
                x, size=self.output_dim, mode="linear", align_corners=False
            )
        elif x.size(-1) > self.output_dim:
            x = x[:, :, :self.output_dim]  # 截断或改用自适应池化

        return x  # [B, 7, 5000]


# 损失模块 ----------------------------------------------------------
class DynamicChannelLoss(nn.Module):
    """动态加权通道损失"""

    def __init__(self):
        super().__init__()
        self.mae = nn.L1Loss(reduction='none')
        self.mse = nn.MSELoss(reduction='none')
        self.weights = nn.Parameter(torch.ones(8))  # 可学习通道权重

    def spectral_loss(self, pred, target):
        # 使用汉宁窗减少频谱泄漏
        window = torch.hann_window(128, device=pred.device)
        stft_p = torch.stft(pred, n_fft=128, window=window, return_complex=True)
        stft_t = torch.stft(target, n_fft=128, window=window, return_complex=True)
        return torch.mean(torch.abs(stft_p - stft_t))

    def calculate_snr(self, pred, target, eps=1e-8):
        """计算SNR（单位：dB），仅用于监控"""
        noise = torch.abs(pred - target)
        signal_power = torch.sum(target ** 2, dim=2)  # [B, C]
        noise_power = torch.sum(noise ** 2, dim=2)    # [B, C]
        snr = 10 * torch.log10(signal_power / (noise_power + eps))  # [B, C]
        return snr

    def forward(self, pred, target):
        # pred: [B,8,2000], target: [B,8,2000]
        B, C, T = pred.shape
        norm_weights = torch.softmax(self.weights, dim=0)  # 归一化权重 [C]
        normalized_pred = normalize_time_series(pred)  # 归一化预测
        normalized_target = normalize_time_series(target)


        # 初始化总损失
        total_mae = 0.0
        total_mse = 0.0
        total_freq = 0.0
        total_cc = 0.0

        # 遍历通道
        for ch in range(C):

            # filtered_target = torch.zeros_like(target[:, ch])  # 新建一个张量
            # filtered_pred = torch.zeros_like(pred[:, ch])
            # for b in range(filtered_target.shape[0]):  # 遍历所有通道（64个）
            #     filtered_target[b, :] = torch_lowpass(target[:, ch][b, :], cutoff=40, fs=500)
            #     # filtered_pred[b, :] = torch_lowpass(pred[:, ch][b, :], cutoff=50, fs=500)
            # time_mae = self.mae(pred[:, ch], filtered_target).mean()  # [B, T] -> 标量
            # time_mse = self.mse(pred[:, ch], filtered_target).mean()
            # #
            # # # 频域损失
            # freq = self.spectral_loss(pred[:, ch], filtered_target)

            # 时域损失
            # with torch.no_grad():
            #     for batch in range(target[:, ch].shape[0]):  # Loop through all 64 channels
            #         target[:, ch][batch, :] = torch_lowpass(target[:, ch][batch, :], cutoff=50, fs=500)


            # time_mae = self.mae(filtered_pred, filtered_target).mean()  # [B, T] -> 标量
            # time_mse = self.mse(filtered_pred, filtered_target).mean()
            # freq = self.spectral_loss(filtered_pred, filtered_target)




            time_mae = self.mae(pred[:, ch], target[:, ch]).mean()  # [B, T] -> 标量
            time_mse = self.mse(pred[:, ch], target[:, ch]).mean()
            #
            # # 频域损失
            freq = self.spectral_loss(pred[:, ch], target[:, ch])

            # 相关系数损失（新增部分）
            pred_ch = normalized_pred[:, ch, :]  # [B, T]
            target_ch = normalized_target[:, ch, :]
            pred_mean = torch.mean(pred_ch, dim=1, keepdim=True)
            target_mean = torch.mean(target_ch, dim=1, keepdim=True)
            covariance = torch.mean((pred_ch - pred_mean) * (target_ch - target_mean), dim=1)
            std_pred = torch.std(pred_ch, dim=1, unbiased=False)
            std_target = torch.std(target_ch, dim=1, unbiased=False)
            corr = covariance / (std_pred * std_target + 1e-8)
            cc_loss_ch = -torch.mean(corr)  # 最小化负相关系数以最大化正相关

            # 加权累加（权重作用于通道）
            w = norm_weights[ch]
            total_mae += time_mae * w
            total_mse += time_mse * w
            total_freq += freq * w
            total_cc += cc_loss_ch * w  # 累加CC损失

        # 对通道维度求平均（关键修改）
        total_mae_loss = total_mae
        total_mse_loss = total_mse
        total_freq_loss = total_freq
        total_cc_loss = total_cc

        snr = self.calculate_snr(pred, target)  # [B, C]
        snr_mean = snr.mean()

        return total_mae_loss, total_mse_loss, total_freq_loss,total_cc_loss

class DynamicChannelLoss_1(nn.Module):
    """动态加权通道损失"""

    def __init__(self):
        super().__init__()
        self.mae = nn.L1Loss(reduction='none')
        self.mse = nn.MSELoss(reduction='none')
        self.weights = nn.Parameter(torch.ones(7))  # 可学习通道权重

    def spectral_loss(self, pred, target):
        # 使用汉宁窗减少频谱泄漏
        window = torch.hann_window(128, device=pred.device)
        stft_p = torch.stft(pred, n_fft=128, window=window, return_complex=True)
        stft_t = torch.stft(target, n_fft=128, window=window, return_complex=True)
        return torch.mean(torch.abs(stft_p - stft_t))

    def forward(self, pred, target):
        # pred: [B,8,2000], target: [B,8,2000]
        total_loss = 0
        norm_weights = torch.softmax(self.weights, dim=0)  # 归一化权重

        for ch in range(pred.shape[1]):
            # 时域损失
            mae_loss = self.mae(pred[:, ch], target[:, ch]).mean()
            mse_loss = self.mse(pred[:, ch], target[:, ch]).mean()

            # 频域损失
            freq_loss = self.spectral_loss(pred[:, ch], target[:, ch])

            # 动态加权
            ch_loss = (mse_loss + 0.3 * freq_loss) * norm_weights[ch]
            total_loss += ch_loss

        return total_loss,total_loss,total_loss,total_loss

class TemporalConv1DBlock(nn.Module):

    def __init__(
            self,
            n_in_channel,
            n_layer,
            n_out_channels,
            conv_kernel_sizes,
            pool_kernel_sizes,
            p_dropouts,
            activation
    ):
        super().__init__()
        if not isinstance(conv_kernel_sizes, list) or len(conv_kernel_sizes) != n_layer:
            raise ValueError(f"Expected conv_kernel_sizes to have length {n_layer}")
        if not isinstance(pool_kernel_sizes, list) or len(pool_kernel_sizes) != n_layer:
            raise ValueError(f"Expected pool_kernel_sizes to have length {n_layer}")
        if not isinstance(n_out_channels, list) or len(n_out_channels) != n_layer:
            raise ValueError(f"Expected out_channels to have length {n_layer}")
        if not isinstance(p_dropouts, list) or len(p_dropouts) != n_layer:
            raise ValueError(f"Expected p_dropouts to have length {n_layer}")

        self.conv_layers = nn.ModuleList()

        n_out_channels.insert(0, n_in_channel)
        for i_layer in range(n_layer):
            self.conv_layers.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=n_out_channels[i_layer],
                        out_channels=n_out_channels[i_layer + 1],
                        kernel_size=conv_kernel_sizes[i_layer],
                    ),
                    nn.BatchNorm1d(n_out_channels[i_layer + 1]),
                    nn.ReLU() if activation == 'relu' else nn.ELU(),
                    nn.MaxPool1d(kernel_size=pool_kernel_sizes[i_layer]),
                    nn.Dropout(p=p_dropouts[i_layer]),
                )
            )

    def forward(self, x):
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        return x


class SpatialConvBlock(nn.Module):
    def __init__(
            self,
            n_in_channel,
            n_layer,
            n_out_channels,
            conv_kernel_lengths,
            pool_kernel_lengths,
            p_dropouts,
            activation
    ):
        super().__init__()
        if not isinstance(conv_kernel_lengths, list) or len(conv_kernel_lengths) != n_layer:
            raise ValueError(f"Expected conv_kernel_sizes to have length {n_layer}")
        if not isinstance(pool_kernel_lengths, list) or len(pool_kernel_lengths) != n_layer:
            raise ValueError(f"Expected pool_kernel_sizes to have length {n_layer}")
        if not isinstance(n_out_channels, list) or len(n_out_channels) != n_layer:
            raise ValueError(f"Expected out_channels to have length {n_layer}")
        if not isinstance(p_dropouts, list) or len(p_dropouts) != n_layer:
            raise ValueError(f"Expected p_dropouts to have length {n_layer}")
        self.conv_layers = nn.ModuleList()

        n_out_channels.insert(0, n_in_channel)
        for i_layer in range(n_layer):
            self.conv_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=n_out_channels[i_layer],
                        out_channels=n_out_channels[i_layer + 1],
                        kernel_size=(1, conv_kernel_lengths[i_layer]),
                    ),
                    nn.BatchNorm2d(n_out_channels[i_layer + 1]),
                    nn.ReLU() if activation == 'relu' else nn.ELU(),
                    nn.MaxPool2d(kernel_size=(1, pool_kernel_lengths[i_layer])),
                    nn.Dropout(p=p_dropouts[i_layer]),
                )
            )

    def forward(self, x):
        assert len(x.shape) == 3, "Expected 3D input"
        x = x.unsqueeze(1) # [B, C, T] -> [B, 1, C, T]
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        #  [B, N, C, T0]
        x = x.view(x.size(0), 1, x.size(2), -1) # [B, N, C, T0] -> [B, 1, C, T0 * N]
        x = x.squeeze(1)
        assert len(x.shape) == 3, "Expected 3D output"
        return x


class EEGFeatureExtractor(nn.Module):

    def __init__(self, n_chans, n_times, temporal_cfg, spatial_cfg):
        super().__init__()
        self.temporal_conv_block = TemporalConv1DBlock(**temporal_cfg)
        self.spatial_conv_block = SpatialConvBlock(**spatial_cfg)

    def forward(self, x):
        temporal_x = self.temporal_conv_block(x)
        spatial_x = self.spatial_conv_block(x)
        return temporal_x, spatial_x


class EMGFeatureExtractor(nn.Module):

    def __init__(self, n_chans, n_times, temporal_cfg, spatial_cfg):
        super().__init__()

        self.temporal_conv_block = TemporalConv1DBlock(**temporal_cfg)
        self.spatial_conv_block = SpatialConvBlock(**spatial_cfg)

    def forward(self, x):
        temporal_x = self.temporal_conv_block(x)
        spatial_x = self.spatial_conv_block(x)
        return temporal_x, spatial_x


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, emb_size, num_heads=8, drop_prob=0.5):
        super().__init__()
        assert emb_size % num_heads == 0
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.scaling = (self.emb_size // self.num_heads) ** (1 / 2)

        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.attention_dropout = nn.Dropout(drop_prob)
        self.projection = nn.Linear(emb_size, emb_size)
        self.dropout = nn.Dropout(p=drop_prob)
        self.norm = nn.LayerNorm(emb_size)

    def forward(self, x_a, x_b):
        # batch, embeddings, emb_size
        # modal_a for Q, modal_b for K, V
        queries_a = rearrange(self.queries(x_a), 'b q (h d) -> b h q d', h=self.num_heads)
        keys_b = rearrange(self.keys(x_b), 'b k (h d) -> b h k d', h=self.num_heads)
        values_b = rearrange(self.values(x_b), 'b v (h d) -> b h v d', h=self.num_heads)

        energy_b = torch.einsum('b h q d, b h k d -> b h q k', queries_a, keys_b)
        attention_b2a = F.softmax(energy_b / self.scaling, dim=-1)
        attention_b2a = self.attention_dropout(attention_b2a)
        out_a = torch.einsum('b h q k, b h v d -> b h q d', attention_b2a, values_b)
        out_a = rearrange(out_a, 'b h q d -> b q (h d)')
        # linear for multi head
        out_a = self.projection(out_a)
        # drop out
        out_a = self.dropout(out_a)
        # residual add
        out_a = out_a + x_a
        # layer normalize
        out_a = self.norm(out_a)

        return out_a


class FeedForwardBlock(nn.Module):
    def __init__(self, emb_size, expansion=4, drop_prob=0.5):
        super().__init__()
        self.feedforward = nn.Sequential(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_prob),
            nn.Linear(expansion * emb_size, emb_size)
        )
        self.dropout = nn.Dropout(p=drop_prob)
        self.norm = nn.LayerNorm(emb_size)

    def forward(self, x):
        out_x = self.feedforward(x)
        out_x = self.dropout(out_x)
        x = x + out_x
        x = self.norm(x)
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, emb_size, num_heads=8, drop_prob=0.5):
        super().__init__()

        self.eeg_cross_attention = MultiHeadCrossAttention(emb_size, num_heads, drop_prob)
        self.eeg_feedforward = FeedForwardBlock(emb_size)
        self.emg_cross_attention = MultiHeadCrossAttention(emb_size, num_heads, drop_prob)
        self.emg_feedforward = FeedForwardBlock(emb_size)

    def forward(self, x_eeg, x_emg):
        x_eeg_ca = self.eeg_cross_attention(x_eeg, x_emg)
        x_eeg_ca = self.eeg_feedforward(x_eeg_ca)

        x_emg_ca = self.emg_cross_attention(x_emg, x_eeg)
        x_emg_ca = self.emg_feedforward(x_emg_ca)

        x = torch.cat([x_eeg_ca, x_emg_ca], dim=1)
        return x

class EEGEMGFEATURE_RES_CS(nn.Module):
    def __init__(self, n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs, p_dropout=0.5):
        super(EEGEMGFEATURE_RES_CS, self).__init__()
        self.n_chans_eeg = n_chans_eeg
        self.n_chans_emg = n_chans_emg
        self.n_times_eeg = n_times_eeg
        self.n_times_emg = n_times_emg
        self.n_outputs = n_outputs
        self.p_dropout = p_dropout
        self.drop_prob = p_dropout
        self.spatial_conv_padding_dim = 64

        # eeg feature extractor
        eeg_temporal_cfg = {
            'n_in_channel': n_chans_eeg,
            'n_layer': 2,
            'n_out_channels': [32, 64],
            'conv_kernel_sizes': [2, 2],
            'pool_kernel_sizes': [4, 4],
            'p_dropouts': [0.25, 0.25],
            'activation': 'elu'
        }
        eeg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 8],
            'p_dropouts': [0.5, 0.5],
            'activation': 'elu'
        }

        self.eeg_feature_extractor = EEGFeatureExtractor(
            self.n_chans_eeg, self.n_times_eeg, eeg_temporal_cfg, eeg_spatial_cfg
        )

        # emg feature extractor
        emg_temporal_cfg = {
            'n_in_channel': n_chans_emg,
            'n_layer': 3,
            'n_out_channels': [64, 64, 64],
            'conv_kernel_sizes': [3, 3, 3],
            'pool_kernel_sizes': [4, 4, 4],
            'p_dropouts': [0.25, 0.25, 0.25],
            'activation': 'relu'
        }
        emg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 16],
            'p_dropouts': [0.5, 0.5],
            'activation': 'relu'
        }
        self.emg_feature_extractor = EMGFeatureExtractor(
            self.n_chans_emg, self.n_times_emg, emg_temporal_cfg, emg_spatial_cfg
        )

        tfeat_out_eeg, sfeat_out_eeg = self.eeg_feature_extractor(
            torch.ones((1, self.n_chans_eeg, self.n_times_eeg), dtype=torch.float32)
        )


        tfeat_out_emg, sfeat_out_emg = self.emg_feature_extractor(
            torch.ones((1, self.n_chans_emg, self.n_times_emg), dtype=torch.float32)
        )

        # 对比学习投影头
        self.eeg_proj = nn.Sequential(
            nn.Linear(tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] + sfeat_out_eeg.shape[1] * sfeat_out_eeg.shape[2],
                      512),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(512, 256),
            nn.Dropout(p=self.p_dropout),
            nn.LayerNorm(256)
        )
        self.emg_proj = nn.Sequential(
            nn.Linear(tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] + sfeat_out_emg.shape[1] * sfeat_out_emg.shape[2],
                      512),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(512, 256),
            nn.Dropout(p=self.p_dropout),
            nn.LayerNorm(256)
        )

        self.decoder = MultiChannelDecoder()

        # 初始化损失函数
        self.loss_fn = DynamicChannelLoss()

        self.temporal_cross_attention_block = CrossAttentionBlock(
            emb_size=64, num_heads=8, drop_prob=0.5
        )
        self.spatial_cross_attention_block = CrossAttentionBlock(
            emb_size=self.spatial_conv_padding_dim, num_heads=4, drop_prob=0.5
        )

        self.temporal_dropout = nn.Dropout(p=self.drop_prob)
        self.spatial_dropout = nn.Dropout(p=self.drop_prob)

        self.classifier_block = nn.Sequential(
            nn.Linear(
                tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] +
                tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] +
                sfeat_out_eeg.shape[1] * self.spatial_conv_padding_dim +
                sfeat_out_emg.shape[1] * self.spatial_conv_padding_dim,
                self.n_outputs
            ),
        )


    def forward(self, x_eeg, x_emg):
        x_eeg_tfeat, x_eeg_sfeat = self.eeg_feature_extractor(x_eeg)
        x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(x_emg)


        eeg_feature = torch.cat([ x_eeg_tfeat.flatten(1), x_eeg_sfeat.flatten(1),], dim=1)
        emg_feature = torch.cat([ x_emg_tfeat.flatten(1), x_emg_sfeat.flatten(1),], dim=1)
        # 对比学习分支
        z_eeg = self.eeg_proj(eeg_feature)
        z_emg = self.emg_proj(emg_feature)

        # 分类分支
        # 时间特征和空间特征
        x_eeg_tfeat, x_emg_tfeat = x_eeg_tfeat.transpose(1, 2), x_emg_tfeat.transpose(1, 2)
        # print(f"x_eeg_tfeat的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat的形状: {x_emg_sfeat.shape}")

        # b, l, e0 => b, l, e   ||padding
        # 最后一个维度填充到64
        x_eeg_sfeat = F.pad(x_eeg_sfeat, (0, self.spatial_conv_padding_dim - x_eeg_sfeat.size(2)))
        x_emg_sfeat = F.pad(x_emg_sfeat, (0, self.spatial_conv_padding_dim - x_emg_sfeat.size(2)))
        # print(f"x_eeg_tfeat_after_pad的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat_after_pad的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat_after_pad的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat_after_pad的形状: {x_emg_sfeat.shape}")

        x_temporal = self.temporal_cross_attention_block(x_eeg_tfeat, x_emg_tfeat)
        x_spatial = self.spatial_cross_attention_block(x_eeg_sfeat, x_emg_sfeat)
        x_temporal = self.temporal_dropout(x_temporal)
        x_spatial = self.spatial_dropout(x_spatial)
        # print(x_temporal.shape, x_spatial.shape)

        x = torch.cat([x_temporal.flatten(1), x_spatial.flatten(1)], dim=1)
        # print(x.shape)
        x = self.classifier_block(x)

        # h = self.encoder(x_emg)
        reconstructed_emg = self.decoder(z_eeg)
        # reconstructed_emg = normalize_time_series(reconstructed_emg)
        # x_emg = normalize_time_series(x_emg)
        # [...,::5]

        mae_loss,mse_loss,freq_loss,snr = self.loss_fn(reconstructed_emg, x_emg)


        return z_eeg, z_emg, x,reconstructed_emg,mae_loss,mse_loss,freq_loss,snr

class EEGEMGFEATURE_RES_CS_CIR(nn.Module):
    def __init__(self, n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs, p_dropout=0.5):
        super(EEGEMGFEATURE_RES_CS_CIR, self).__init__()
        self.n_chans_eeg = n_chans_eeg
        self.n_chans_emg = n_chans_emg
        self.n_times_eeg = n_times_eeg
        self.n_times_emg = n_times_emg
        self.n_outputs = n_outputs
        self.p_dropout = p_dropout
        self.drop_prob = p_dropout
        self.spatial_conv_padding_dim = 64

        # eeg feature extractor
        eeg_temporal_cfg = {
            'n_in_channel': n_chans_eeg,
            'n_layer': 2,
            'n_out_channels': [32, 64],
            'conv_kernel_sizes': [2, 2],
            'pool_kernel_sizes': [4, 4],
            'p_dropouts': [0.25, 0.25],
            'activation': 'elu'
        }
        eeg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 8],
            'p_dropouts': [0.5, 0.5],
            'activation': 'elu'
        }

        self.eeg_feature_extractor = EEGFeatureExtractor(
            self.n_chans_eeg, self.n_times_eeg, eeg_temporal_cfg, eeg_spatial_cfg
        )

        # emg feature extractor
        emg_temporal_cfg = {
            'n_in_channel': n_chans_emg,
            'n_layer': 3,
            'n_out_channels': [64, 64, 64],
            'conv_kernel_sizes': [3, 3, 3],
            'pool_kernel_sizes': [4, 4, 4],
            'p_dropouts': [0.25, 0.25, 0.25],
            'activation': 'relu'
        }
        emg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 16],
            'p_dropouts': [0.5, 0.5],
            'activation': 'relu'
        }
        self.emg_feature_extractor = EMGFeatureExtractor(
            self.n_chans_emg, self.n_times_emg, emg_temporal_cfg, emg_spatial_cfg
        )

        tfeat_out_eeg, sfeat_out_eeg = self.eeg_feature_extractor(
            torch.ones((1, self.n_chans_eeg, self.n_times_eeg), dtype=torch.float32)
        )


        tfeat_out_emg, sfeat_out_emg = self.emg_feature_extractor(
            torch.ones((1, self.n_chans_emg, self.n_times_emg), dtype=torch.float32)
        )

        # 对比学习投影头
        self.eeg_proj = nn.Sequential(
            nn.Linear(tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] + sfeat_out_eeg.shape[1] * sfeat_out_eeg.shape[2],
                      2048),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(2048, 2048),
            nn.LayerNorm(2048)
        )
        self.emg_proj = nn.Sequential(
            nn.Linear(tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] + sfeat_out_emg.shape[1] * sfeat_out_emg.shape[2],
                      2048),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(2048, 2048),
            nn.LayerNorm(2048)
        )
        self.decoder = MultiChannelDecoder_2()

        # 初始化损失函数
        self.loss_fn = DynamicChannelLoss()

        self.temporal_cross_attention_block = CrossAttentionBlock(
            emb_size=64, num_heads=8, drop_prob=0.5
        )
        self.spatial_cross_attention_block = CrossAttentionBlock(
            emb_size=self.spatial_conv_padding_dim, num_heads=4, drop_prob=0.5
        )

        self.temporal_dropout = nn.Dropout(p=self.drop_prob)
        self.spatial_dropout = nn.Dropout(p=self.drop_prob)

        self.classifier_block = nn.Sequential(
            nn.Linear(
                tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] +
                tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] +
                sfeat_out_eeg.shape[1] * self.spatial_conv_padding_dim +
                sfeat_out_emg.shape[1] * self.spatial_conv_padding_dim,
                self.n_outputs
            ),
        )




    def forward(self, x_eeg, x_emg):
        x_eeg_tfeat, x_eeg_sfeat = self.eeg_feature_extractor(x_eeg)
        x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(x_emg)


        eeg_feature = torch.cat([ x_eeg_tfeat.flatten(1), x_eeg_sfeat.flatten(1),], dim=1)
        emg_feature = torch.cat([ x_emg_tfeat.flatten(1), x_emg_sfeat.flatten(1),], dim=1)

        # 对比学习分支
        z_eeg = self.eeg_proj(eeg_feature)
        z_emg = self.emg_proj(emg_feature)



        # h = self.encoder(x_emg)

        # 新增emg重建输出,重建分支


        reconstructed_emg = self.decoder(z_eeg)
        mae_loss,mse_loss,freq_loss,snr = self.loss_fn(reconstructed_emg, x_emg)

        # 重建后分类分支
        # 时间特征和空间特征
        # x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(x_emg - reconstructed_emg)
        x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(reconstructed_emg)

        x_eeg_tfeat, x_emg_tfeat = x_eeg_tfeat.transpose(1, 2), x_emg_tfeat.transpose(1, 2)
        # print(f"x_eeg_tfeat的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat的形状: {x_emg_sfeat.shape}")

        # b, l, e0 => b, l, e   ||padding
        # 最后一个维度填充到64
        x_eeg_sfeat = F.pad(x_eeg_sfeat, (0, self.spatial_conv_padding_dim - x_eeg_sfeat.size(2)))
        x_emg_sfeat = F.pad(x_emg_sfeat, (0, self.spatial_conv_padding_dim - x_emg_sfeat.size(2)))
        # print(f"x_eeg_tfeat_after_pad的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat_after_pad的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat_after_pad的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat_after_pad的形状: {x_emg_sfeat.shape}")

        x_temporal = self.temporal_cross_attention_block(x_eeg_tfeat, x_emg_tfeat)
        x_spatial = self.spatial_cross_attention_block(x_eeg_sfeat, x_emg_sfeat)
        x_temporal = self.temporal_dropout(x_temporal)
        x_spatial = self.spatial_dropout(x_spatial)
        # print(x_temporal.shape, x_spatial.shape)

        x = torch.cat([x_temporal.flatten(1), x_spatial.flatten(1)], dim=1)
        # print(x.shape)
        x = self.classifier_block(x)

        return z_eeg, z_emg, x,reconstructed_emg,mae_loss,mse_loss,freq_loss,snr

class EEGEMGFEATURE_RES_CS_1000(nn.Module):
    def __init__(self, n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs, p_dropout=0.5):
        super(EEGEMGFEATURE_RES_CS_1000, self).__init__()
        self.n_chans_eeg = n_chans_eeg
        self.n_chans_emg = n_chans_emg
        self.n_times_eeg = n_times_eeg
        self.n_times_emg = n_times_emg
        self.n_outputs = n_outputs
        self.p_dropout = p_dropout
        self.drop_prob = p_dropout
        self.spatial_conv_padding_dim = 64

        # eeg feature extractor
        eeg_temporal_cfg = {
            'n_in_channel': n_chans_eeg,
            'n_layer': 2,
            'n_out_channels': [32, 64],
            'conv_kernel_sizes': [2, 2],
            'pool_kernel_sizes': [4, 4],
            'p_dropouts': [0.25, 0.25],
            'activation': 'elu'
        }
        eeg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 8],
            'p_dropouts': [0.5, 0.5],
            'activation': 'elu'
        }

        self.eeg_feature_extractor = EEGFeatureExtractor(
            self.n_chans_eeg, self.n_times_eeg, eeg_temporal_cfg, eeg_spatial_cfg
        )

        # emg feature extractor
        emg_temporal_cfg = {
            'n_in_channel': n_chans_emg,
            'n_layer': 3,
            'n_out_channels': [64, 64, 64],
            'conv_kernel_sizes': [3, 3, 3],
            'pool_kernel_sizes': [4, 4, 4],
            'p_dropouts': [0.25, 0.25, 0.25],
            'activation': 'relu'
        }
        emg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 16],
            'p_dropouts': [0.5, 0.5],
            'activation': 'relu'
        }
        self.emg_feature_extractor = EMGFeatureExtractor(
            self.n_chans_emg, self.n_times_emg, emg_temporal_cfg, emg_spatial_cfg
        )

        tfeat_out_eeg, sfeat_out_eeg = self.eeg_feature_extractor(
            torch.ones((1, self.n_chans_eeg, self.n_times_eeg), dtype=torch.float32)
        )


        tfeat_out_emg, sfeat_out_emg = self.emg_feature_extractor(
            torch.ones((1, self.n_chans_emg, self.n_times_emg), dtype=torch.float32)
        )

        # 对比学习投影头
        self.eeg_proj = nn.Sequential(
            nn.Linear(tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] + sfeat_out_eeg.shape[1] * sfeat_out_eeg.shape[2],
                      2048),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(2048, 2048),
            nn.LayerNorm(2048)
        )
        self.emg_proj = nn.Sequential(
            nn.Linear(tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] + sfeat_out_emg.shape[1] * sfeat_out_emg.shape[2],
                      2048),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(2048, 2048),
            nn.LayerNorm(2048)
        )

        self.decoder = MultiChannelDecoder()

        # 初始化损失函数
        self.loss_fn = DynamicChannelLoss()

        self.temporal_cross_attention_block = CrossAttentionBlock(
            emb_size=64, num_heads=8, drop_prob=0.5
        )
        self.spatial_cross_attention_block = CrossAttentionBlock(
            emb_size=self.spatial_conv_padding_dim, num_heads=4, drop_prob=0.5
        )

        self.temporal_dropout = nn.Dropout(p=self.drop_prob)
        self.spatial_dropout = nn.Dropout(p=self.drop_prob)

        self.classifier_block = nn.Sequential(
            nn.Linear(
                tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] +
                tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] +
                sfeat_out_eeg.shape[1] * self.spatial_conv_padding_dim +
                sfeat_out_emg.shape[1] * self.spatial_conv_padding_dim,
                self.n_outputs
            ),
        )


    def forward(self, x_eeg, x_emg):
        x_eeg_tfeat, x_eeg_sfeat = self.eeg_feature_extractor(x_eeg)
        x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(x_emg)


        eeg_feature = torch.cat([ x_eeg_tfeat.flatten(1), x_eeg_sfeat.flatten(1),], dim=1)
        emg_feature = torch.cat([ x_emg_tfeat.flatten(1), x_emg_sfeat.flatten(1),], dim=1)
        # 对比学习分支
        z_eeg = self.eeg_proj(eeg_feature)
        z_emg = self.emg_proj(emg_feature)

        # 分类分支
        # 时间特征和空间特征
        x_eeg_tfeat, x_emg_tfeat = x_eeg_tfeat.transpose(1, 2), x_emg_tfeat.transpose(1, 2)
        # print(f"x_eeg_tfeat的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat的形状: {x_emg_sfeat.shape}")

        # b, l, e0 => b, l, e   ||padding
        # 最后一个维度填充到64
        x_eeg_sfeat = F.pad(x_eeg_sfeat, (0, self.spatial_conv_padding_dim - x_eeg_sfeat.size(2)))
        x_emg_sfeat = F.pad(x_emg_sfeat, (0, self.spatial_conv_padding_dim - x_emg_sfeat.size(2)))
        # print(f"x_eeg_tfeat_after_pad的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat_after_pad的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat_after_pad的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat_after_pad的形状: {x_emg_sfeat.shape}")

        x_temporal = self.temporal_cross_attention_block(x_eeg_tfeat, x_emg_tfeat)
        x_spatial = self.spatial_cross_attention_block(x_eeg_sfeat, x_emg_sfeat)
        x_temporal = self.temporal_dropout(x_temporal)
        x_spatial = self.spatial_dropout(x_spatial)
        # print(x_temporal.shape, x_spatial.shape)

        x = torch.cat([x_temporal.flatten(1), x_spatial.flatten(1)], dim=1)
        # print(x.shape)
        x = self.classifier_block(x)

        # h = self.encoder(x_emg)
        reconstructed_emg = self.decoder(z_eeg)
        # random_eeg = torch.rand_like(z_eeg)
        # reconstructed_emg = self.decoder(random_eeg)
        # reconstructed_emg = normalize_time_series(reconstructed_emg)
        # x_emg = normalize_time_series(x_emg)
        # [...,::5]



        mae_loss,mse_loss,freq_loss,snr = self.loss_fn(reconstructed_emg, x_emg[...,::2])


        return z_eeg, z_emg, x,reconstructed_emg,mae_loss,mse_loss,freq_loss,snr

class EEGEMG_CS(nn.Module):
    def __init__(self, n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs, drop_prob=0.5):
        super(EEGEMG_CS, self).__init__()
        self.n_chans_eeg = n_chans_eeg
        self.n_chans_emg = n_chans_emg
        self.n_times_eeg = n_times_eeg
        self.n_times_emg = n_times_emg
        self.n_outputs = n_outputs
        self.drop_prob = drop_prob

        self.spatial_conv_padding_dim = 64

        # eeg feature extractor
        eeg_temporal_cfg = {
            'n_in_channel': n_chans_eeg,
            'n_layer': 2,
            'n_out_channels': [32, 64],
            'conv_kernel_sizes': [2, 2],
            'pool_kernel_sizes': [4, 4],
            'p_dropouts': [0.25, 0.25],
            'activation': 'elu'
        }
        eeg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 8],
            'p_dropouts': [0.5, 0.5],
            'activation': 'elu'
        }
        self.eeg_feature_extractor = EEGFeatureExtractor(n_chans_eeg, n_times_eeg, eeg_temporal_cfg, eeg_spatial_cfg)

        # emg feature extractor
        emg_temporal_cfg = {
            'n_in_channel': n_chans_emg,
            'n_layer': 3,
            'n_out_channels': [64, 64, 64],
            'conv_kernel_sizes': [3, 3, 3],
            'pool_kernel_sizes': [4, 4, 4],
            'p_dropouts': [0.25, 0.25, 0.25],
            'activation': 'relu'
        }
        emg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 16],
            'p_dropouts': [0.5, 0.5],
            'activation': 'relu'
        }
        self.emg_feature_extractor = EMGFeatureExtractor(n_chans_emg, n_times_emg, emg_temporal_cfg, emg_spatial_cfg)

        # 跨模态注意力机制
        self.cross_attn = nn.MultiheadAttention(embed_dim=64, num_heads=8,batch_first=True)

        out_eeg_temporal, out_eeg_spacial = self.eeg_feature_extractor(
            torch.ones((1, self.n_chans_eeg, self.n_times_eeg), dtype=torch.float32)
        )
        out_emg_temporal, out_emg_spacial = self.emg_feature_extractor(
            torch.ones((1, self.n_chans_emg, self.n_times_emg), dtype=torch.float32)
        )

        # print(f"out_eeg_temporal的形状: {out_eeg_temporal.shape}")
        # print(f"out_emg_temporal的形状: {out_emg_temporal.shape}")
        # print(f"out_eeg_spacial的形状: {out_eeg_spacial.shape}")
        # print(f"out_emg_spacial的形状: {out_emg_spacial.shape}")

        # self.temporal_cross_attention_block = CrossAttentionBlock(
        #     emb_size=64, num_heads=8, drop_prob=0.5
        # )
        # self.spatial_cross_attention_block = CrossAttentionBlock(
        #     emb_size=self.spatial_conv_padding_dim, num_heads=4, drop_prob=0.5
        # )
        #
        self.temporal_dropout = nn.Dropout(p=self.drop_prob)
        self.spatial_dropout = nn.Dropout(p=self.drop_prob)

        self.classifier_block = nn.Sequential(
            nn.Linear(
                7808,
                self.n_outputs
            ),
        )

    def forward(self, x_eeg, x_emg):
        x_eeg_tfeat, x_eeg_sfeat = self.eeg_feature_extractor(x_eeg)
        x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(x_emg)
        # b, e, l => b, l, e
        # 时间特征和空间特征
        x_eeg_tfeat, x_emg_tfeat = x_eeg_tfeat.transpose(1, 2), x_emg_tfeat.transpose(1, 2)
        # print(f"x_eeg_tfeat的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat的形状: {x_emg_sfeat.shape}")

        # b, l, e0 => b, l, e   ||padding
        # 最后一个维度填充到64
        x_eeg_sfeat = F.pad(x_eeg_sfeat, (0, self.spatial_conv_padding_dim - x_eeg_sfeat.size(2)))
        x_emg_sfeat = F.pad(x_emg_sfeat, (0, self.spatial_conv_padding_dim - x_emg_sfeat.size(2)))
        # print(f"x_eeg_tfeat_after_pad的形状: {x_eeg_tfeat.shape}")
        # print(f"x_eeg_sfeat_after_pad的形状: {x_eeg_sfeat.shape}")
        # print(f"x_emg_tfeat_after_pad的形状: {x_emg_tfeat.shape}")
        # print(f"x_emg_sfeat_after_pad的形状: {x_emg_sfeat.shape}")

        x_temporal,_ = self.cross_attn(x_eeg_tfeat, x_emg_tfeat,x_emg_tfeat)
        x_spatial,_ = self.cross_attn(x_eeg_sfeat, x_emg_sfeat,x_emg_sfeat)
        x_temporal = self.temporal_dropout(x_temporal)
        x_spatial = self.spatial_dropout(x_spatial)
        # print(x_temporal.shape, x_spatial.shape)

        x = torch.cat([x_temporal.flatten(1), x_spatial.flatten(1)], dim=1)
        # print(x.shape)
        x = self.classifier_block(x)

        return x


class EEGEMGFEATURE_RES(nn.Module):
    def __init__(self, n_chans_eeg, n_chans_emg, n_times_eeg, n_times_emg, n_outputs, p_dropout=0.5):
        super(EEGEMGFEATURE_RES, self).__init__()
        self.n_chans_eeg = n_chans_eeg
        self.n_chans_emg = n_chans_emg
        self.n_times_eeg = n_times_eeg
        self.n_times_emg = n_times_emg
        self.n_outputs = n_outputs
        self.p_dropout = p_dropout
        self.drop_prob = p_dropout
        self.spatial_conv_padding_dim = 64

        # eeg feature extractor
        eeg_temporal_cfg = {
            'n_in_channel': n_chans_eeg,
            'n_layer': 2,
            'n_out_channels': [32, 64],
            'conv_kernel_sizes': [2, 2],
            'pool_kernel_sizes': [4, 4],
            'p_dropouts': [0.25, 0.25],
            'activation': 'elu'
        }
        eeg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 8],
            'p_dropouts': [0.5, 0.5],
            'activation': 'elu'
        }

        self.eeg_feature_extractor = EEGFeatureExtractor(
            self.n_chans_eeg, self.n_times_eeg, eeg_temporal_cfg, eeg_spatial_cfg
        )

        # emg feature extractor
        emg_temporal_cfg = {
            'n_in_channel': n_chans_emg,
            'n_layer': 3,
            'n_out_channels': [64, 64, 64],
            'conv_kernel_sizes': [3, 3, 3],
            'pool_kernel_sizes': [4, 4, 4],
            'p_dropouts': [0.25, 0.25, 0.25],
            'activation': 'relu'
        }
        emg_spatial_cfg = {
            'n_in_channel': 1,  # convert to 3D
            'n_layer': 2,
            'n_out_channels': [2, 4],
            'conv_kernel_lengths': [2, 4],
            'pool_kernel_lengths': [8, 16],
            'p_dropouts': [0.5, 0.5],
            'activation': 'relu'
        }
        self.emg_feature_extractor = EMGFeatureExtractor(
            self.n_chans_emg, self.n_times_emg, emg_temporal_cfg, emg_spatial_cfg
        )

        tfeat_out_eeg, sfeat_out_eeg = self.eeg_feature_extractor(
            torch.ones((1, self.n_chans_eeg, self.n_times_eeg), dtype=torch.float32)
        )


        tfeat_out_emg, sfeat_out_emg = self.emg_feature_extractor(
            torch.ones((1, self.n_chans_emg, self.n_times_emg), dtype=torch.float32)
        )

        # 对比学习投影头
        self.eeg_proj = nn.Sequential(
            nn.Linear(tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] + sfeat_out_eeg.shape[1] * sfeat_out_eeg.shape[2],
                      512),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256)
        )
        self.emg_proj = nn.Sequential(
            nn.Linear(tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] + sfeat_out_emg.shape[1] * sfeat_out_emg.shape[2],
                      512),
            nn.ReLU(),
            nn.Dropout(p=self.p_dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256)
        )

        self.decoder = MultiChannelDecoder()

        # 初始化损失函数
        self.loss_fn = DynamicChannelLoss()

        self.temporal_cross_attention_block = CrossAttentionBlock(
            emb_size=64, num_heads=8, drop_prob=0.5
        )
        self.spatial_cross_attention_block = CrossAttentionBlock(
            emb_size=self.spatial_conv_padding_dim, num_heads=4, drop_prob=0.5
        )

        self.temporal_dropout = nn.Dropout(p=self.drop_prob)
        self.spatial_dropout = nn.Dropout(p=self.drop_prob)

        self.block_classifier = nn.Sequential(
            nn.Dropout(p=self.p_dropout),
            nn.Linear(
                tfeat_out_eeg.shape[1] * tfeat_out_eeg.shape[2] + sfeat_out_eeg.shape[1] * sfeat_out_eeg.shape[2] +
                tfeat_out_emg.shape[1] * tfeat_out_emg.shape[2] + sfeat_out_emg.shape[1] * sfeat_out_emg.shape[2],
                self.n_outputs
            ),
        )


    def forward(self, x_eeg, x_emg):
        x_eeg_tfeat, x_eeg_sfeat = self.eeg_feature_extractor(x_eeg)
        x_emg_tfeat, x_emg_sfeat = self.emg_feature_extractor(x_emg)


        eeg_feature = torch.cat([ x_eeg_tfeat.flatten(1), x_eeg_sfeat.flatten(1),], dim=1)
        emg_feature = torch.cat([ x_emg_tfeat.flatten(1), x_emg_sfeat.flatten(1),], dim=1)
        # 对比学习分支
        z_eeg = self.eeg_proj(eeg_feature)
        z_emg = self.emg_proj(emg_feature)

        # 分类分支
        # 时间特征和空间特征
        # x_eeg_tfeat, x_emg_tfeat = x_eeg_tfeat.transpose(1, 2), x_emg_tfeat.transpose(1, 2)
        # # print(f"x_eeg_tfeat的形状: {x_eeg_tfeat.shape}")
        # # print(f"x_eeg_sfeat的形状: {x_eeg_sfeat.shape}")
        # # print(f"x_emg_tfeat的形状: {x_emg_tfeat.shape}")
        # # print(f"x_emg_sfeat的形状: {x_emg_sfeat.shape}")
        #
        # # b, l, e0 => b, l, e   ||padding
        # # 最后一个维度填充到64
        # x_eeg_sfeat = F.pad(x_eeg_sfeat, (0, self.spatial_conv_padding_dim - x_eeg_sfeat.size(2)))
        # x_emg_sfeat = F.pad(x_emg_sfeat, (0, self.spatial_conv_padding_dim - x_emg_sfeat.size(2)))
        # # print(f"x_eeg_tfeat_after_pad的形状: {x_eeg_tfeat.shape}")
        # # print(f"x_eeg_sfeat_after_pad的形状: {x_eeg_sfeat.shape}")
        # # print(f"x_emg_tfeat_after_pad的形状: {x_emg_tfeat.shape}")
        # # print(f"x_emg_sfeat_after_pad的形状: {x_emg_sfeat.shape}")
        #
        # x_temporal = self.temporal_cross_attention_block(x_eeg_tfeat, x_emg_tfeat)
        # x_spatial = self.spatial_cross_attention_block(x_eeg_sfeat, x_emg_sfeat)
        # x_temporal = self.temporal_dropout(x_temporal)
        # x_spatial = self.spatial_dropout(x_spatial)
        # # print(x_temporal.shape, x_spatial.shape)
        #
        # x = torch.cat([x_temporal.flatten(1), x_spatial.flatten(1)], dim=1)
        # # print(x.shape)
        # x = self.classifier_block(x)

        combined = torch.cat([eeg_feature, emg_feature], dim=1)
        x = self.block_classifier(combined)


        # h = self.encoder(x_emg)
        reconstructed_emg = self.decoder(z_eeg)
        # reconstructed_emg = normalize_time_series(reconstructed_emg)
        # x_emg = normalize_time_series(x_emg)
        # [...,::5]

        mae_loss,mse_loss,freq_loss,snr = self.loss_fn(reconstructed_emg, x_emg)


        return z_eeg, z_emg, x,reconstructed_emg,mae_loss,mse_loss,freq_loss,snr

