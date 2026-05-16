"""
时空序列预测模型（1步输入 → 35步输出）
==========================================
数据格式：
  - 原始目标张量: [B, 36, 35, 67, 73]  (36个时间步, 35通道, 67×73空间)
  - 拆分后：
      输入 (第1步):   [B, 35, 67, 73]       → 编码器输入（初始状态）
      目标 (后35步):  [B, 35, 35, 67, 73]   → 解码器目标

  - 静态场（三分支）：
      渗透率: [N, 35, 67, 73]   ← ./perm_processed/all_perm_samples.pt
      孔隙度: [N, 35, 67, 73]   ← ./por_processed/all_por_samples.pt
      第三场: [N, 35, 67, 73]   ← ./third_processed/all_third_samples.pt
      → 拼接后输入通道: 35 + 35 + 35 + 35 = 140

模型架构：
  编码阶段：空间编码(CNN) → 初始化 ConvLSTM 隐藏状态
  解码阶段：ConvLSTM 自回归推进35步 → 解码器自注意力聚合历史特征 → 空间解码(CNN)
  训练策略：Scheduled Sampling（逐步从 teacher forcing 过渡到自回归）

变更说明（v3）：
  1. 损失历史保存为 Excel（training_history.xlsx），便于外部工具绘图
  2. 预测对比图按「时间步 × 通道」单张保存，目录结构：
       prediction_plots/t{01-35}/ch{00-34}_gt.png
       prediction_plots/t{01-35}/ch{00-34}_pred.png
       prediction_plots/t{01-35}/ch{00-34}_error.png
  3. 色彩范围策略：
       GT/Pred : 每通道跨所有时间步联合 min/max（两图色阶一致）
       Error   : 每张图独立使用自身的实际 min/max（充分利用色彩空间）

作者：Claude | 日期：2026-03-31
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
from pathlib import Path


# ============================================================
# 1. 数据集定义
# ============================================================

class SpatioTemporalDataset(Dataset):
    """
    将 [N, 36, 35, 67, 73] 的时间序列数据拆分为：
      - 输入：第 1 个时间步  [N, 35, 67, 73]
      - 目标：后 35 个时间步 [N, 35, 35, 67, 73]

    支持多个静态输入（渗透率场、孔隙度场、第三场等），
    拼接到输入通道维度上。

    参数:
      temporal_path:   时间序列文件路径，张量形状 [N, 36, 35, 67, 73]
      static_paths:    静态场文件路径列表，每个张量形状 [N, C_s, H, W]
                       例如 ["./perm.pt", "./por.pt", "./third.pt"]
      static_names:    静态场名称列表（用于日志），与 static_paths 一一对应
                       例如 ["渗透率", "孔隙度", "第三场"]
      use_static:      是否将静态场拼接到输入中
      normalize:       是否进行通道级归一化
      pred_steps:      预测时间步数（默认35）
    """

    def __init__(
        self,
        temporal_path: str,
        static_paths: list = None,
        static_names: list = None,
        use_static: bool = False,
        normalize: bool = True,
        pred_steps: int = 35,
    ):
        super().__init__()
        self.pred_steps = pred_steps
        self.use_static = use_static and (static_paths is not None) and len(static_paths) > 0

        # --- 加载时间序列数据 ---
        temporal_data = self._load_tensor(temporal_path, "时间序列")
        assert temporal_data.dim() == 5, (
            f"时间序列数据应为5维 [N, T, C, H, W]，实际为 {temporal_data.shape}"
        )
        N, T, C, H, W = temporal_data.shape
        assert T >= 1 + pred_steps, (
            f"时间步数 {T} 不够，需要至少 {1 + pred_steps} 步"
        )

        # 拆分：第1步为输入，后续 pred_steps 步为目标
        self.inputs = temporal_data[:, 0].float()                        # [N, C, H, W]
        self.targets = temporal_data[:, 1:1 + pred_steps].float()        # [N, 35, C, H, W]

        # --- 加载多个静态数据（可选）---
        self.statics = []
        self.static_means = []
        self.static_stds = []
        self.static_channels = 0

        if self.use_static:
            if static_names is None:
                static_names = [f"静态场{i}" for i in range(len(static_paths))]
            assert len(static_names) == len(static_paths), (
                f"static_names 长度 ({len(static_names)}) 与 static_paths 长度 ({len(static_paths)}) 不匹配"
            )

            for path, name in zip(static_paths, static_names):
                if path is not None and os.path.exists(path):
                    static_data = self._load_tensor(path, name)
                    assert static_data.dim() == 4, (
                        f"{name}数据应为4维 [N, C, H, W]，实际为 {static_data.shape}"
                    )
                    assert static_data.shape[0] == N, (
                        f"{name}样本数 ({static_data.shape[0]}) 与时间序列样本数 ({N}) 不匹配"
                    )
                    assert static_data.shape[2] == H and static_data.shape[3] == W, (
                        f"{name}空间维度 ({static_data.shape[2]}×{static_data.shape[3]}) "
                        f"与时间序列 ({H}×{W}) 不匹配"
                    )
                    static_data = static_data.float()
                    self.statics.append(static_data)
                    self.static_channels += static_data.shape[1]
                    print(f"[数据集] 已加载{name}，形状: {static_data.shape}，通道数: {static_data.shape[1]}")
                else:
                    print(f"[数据集] 警告：{name}路径不存在或为None，跳过: {path}")

            if len(self.statics) == 0:
                self.use_static = False
                print("[数据集] 未成功加载任何静态场，禁用静态输入")
            else:
                print(f"[数据集] 静态场总通道数: {self.static_channels}，"
                      f"拼接后输入通道数: {C + self.static_channels}")

        # --- 归一化 ---
        self.normalize = normalize
        if normalize:
            all_frames = torch.cat(
                [self.inputs.unsqueeze(1), self.targets], dim=1
            )  # [N, 36, C, H, W]
            self.temporal_mean = all_frames.mean(dim=(0, 1, 3, 4), keepdim=True)  # [1,1,C,1,1]
            self.temporal_std = all_frames.std(dim=(0, 1, 3, 4), keepdim=True) + 1e-8
            del all_frames

            mean_sq = self.temporal_mean.squeeze(1)  # [1, C, 1, 1]
            std_sq = self.temporal_std.squeeze(1)
            self.inputs = (self.inputs - mean_sq) / std_sq
            self.targets = (self.targets - self.temporal_mean) / self.temporal_std

            for i in range(len(self.statics)):
                s_mean = self.statics[i].mean(dim=(0, 2, 3), keepdim=True)
                s_std = self.statics[i].std(dim=(0, 2, 3), keepdim=True) + 1e-8
                self.static_means.append(s_mean)
                self.static_stds.append(s_std)
                self.statics[i] = (self.statics[i] - s_mean) / s_std

        print(f"[数据集] 样本数: {N}")
        print(f"[数据集] 输入形状: {self.inputs.shape}  (第1步)")
        print(f"[数据集] 目标形状: {self.targets.shape}  (后{pred_steps}步)")

    def _load_tensor(self, path, name="数据"):
        """加载 .pt 文件，自动处理 dict 格式"""
        data = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(data, dict):
            if "inputs" in data and "targets" in data:
                print(f"[数据集] {name}文件为 inputs/targets 字典，拼接为完整序列")
                inputs = data["inputs"]
                targets = data["targets"]
                if inputs.dim() == 4 and targets.dim() == 5:
                    return torch.cat([inputs.unsqueeze(1), targets], dim=1)
                return targets
            key = list(data.keys())[0]
            print(f"[数据集] {name}文件为字典，使用键 '{key}'")
            data = data[key]
        return data

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x0 = self.inputs[idx]          # [C, H, W]
        y_seq = self.targets[idx]      # [T_out, C, H, W]

        if self.use_static and len(self.statics) > 0:
            static_list = [s[idx] for s in self.statics]
            x0 = torch.cat([x0] + static_list, dim=0)

        return x0, y_seq

    def denormalize(self, pred):
        """将模型预测反归一化回原始尺度"""
        if not self.normalize:
            return pred
        device = pred.device
        mean = self.temporal_mean.to(device)
        std = self.temporal_std.to(device)
        if pred.dim() == 5:
            return pred * std + mean
        else:
            return pred * std.squeeze(1) + mean.squeeze(1)


# ============================================================
# 2. 模型组件
# ============================================================

def get_group_norm(channels, preferred_groups=8):
    """自动选择能整除 channels 的 group 数"""
    for g in [preferred_groups, 4, 2, 1]:
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class ConvLSTMCell(nn.Module):
    """卷积LSTM单元，带 peephole 连接。"""

    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels, 4 * hidden_channels,
            kernel_size=kernel_size, padding=padding, bias=True
        )
        self.peephole_f = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))
        self.peephole_i = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))
        self.peephole_o = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))

    def forward(self, x, state):
        h, c = state
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i + self.peephole_i * c)
        f = torch.sigmoid(f + self.peephole_f * c)
        g = torch.tanh(g)
        c_next = f * c + i * g
        o = torch.sigmoid(o + self.peephole_o * c_next)
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, height, width, device):
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
        )


class ResBlock(nn.Module):
    """带残差连接的卷积块"""

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            get_group_norm(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            get_group_norm(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.net(x) + x)


class SpatialEncoder(nn.Module):
    """空间编码器：[B, C, H, W] → [B, latent, H, W]"""

    def __init__(self, in_channels, latent_channels):
        super().__init__()
        mid = (in_channels + latent_channels) // 2
        if mid % 2 != 0:
            mid += 1

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1),
            get_group_norm(mid),
            nn.GELU(),
            ResBlock(mid),
            nn.Conv2d(mid, latent_channels, 3, padding=1),
            get_group_norm(latent_channels),
            nn.GELU(),
        )
        self.skip = (
            nn.Conv2d(in_channels, latent_channels, 1)
            if in_channels != latent_channels else nn.Identity()
        )

    def forward(self, x):
        return self.net(x) + self.skip(x)


class SpatialDecoder(nn.Module):
    """空间解码器：[B, hidden, H, W] → [B, C_out, H, W]"""

    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        mid = (hidden_channels + out_channels) // 2
        if mid % 2 != 0:
            mid += 1

        self.net = nn.Sequential(
            nn.Conv2d(hidden_channels, mid, 3, padding=1),
            get_group_norm(mid),
            nn.GELU(),
            ResBlock(mid),
            nn.Conv2d(mid, mid, 3, padding=1),
            get_group_norm(mid),
            nn.GELU(),
            nn.Conv2d(mid, out_channels, 3, padding=1),
        )
        self.skip = (
            nn.Conv2d(hidden_channels, out_channels, 1)
            if hidden_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        return self.net(x) + self.skip(x)


class DecoderSelfAttention(nn.Module):
    """
    解码器自注意力：让当前解码步关注之前所有已生成步的隐藏状态。
    """

    def __init__(self, hidden_channels):
        super().__init__()
        self.query_proj = nn.Conv2d(hidden_channels, hidden_channels, 1)
        self.key_proj = nn.Conv2d(hidden_channels, hidden_channels, 1)
        self.value_proj = nn.Conv2d(hidden_channels, hidden_channels, 1)
        self.out_proj = nn.Conv2d(hidden_channels, hidden_channels, 1)
        self.scale = hidden_channels ** -0.5
        self.norm = get_group_norm(hidden_channels)

    def forward(self, query, past_hidden):
        B, C, H, W = query.shape

        if past_hidden is None or past_hidden.shape[1] == 0:
            return query

        t = past_hidden.shape[1]

        q = self.query_proj(query)
        q_pool = q.mean(dim=(-2, -1))

        k = self.key_proj(past_hidden.reshape(B * t, C, H, W))
        k_pool = k.mean(dim=(-2, -1)).view(B, t, C)

        v = self.value_proj(past_hidden.reshape(B * t, C, H, W))
        v = v.view(B, t, C, H, W)

        attn = torch.einsum("bc,btc->bt", q_pool, k_pool) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = torch.einsum("bt,btchw->bchw", attn, v)
        out = self.out_proj(out)
        out = self.norm(out + query)

        return out


class InitialStateGenerator(nn.Module):
    """
    初始状态生成器：将编码后的单帧特征转化为 ConvLSTM 各层的初始 (h, c)。
    """

    def __init__(self, latent_channels, hidden_channels, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.proj = nn.ModuleList()
        for _ in range(num_layers):
            self.proj.append(nn.Sequential(
                nn.Conv2d(latent_channels, hidden_channels * 2, 1),
                get_group_norm(hidden_channels * 2),
                nn.Tanh(),
            ))

    def forward(self, z):
        states = []
        for proj in self.proj:
            hc = proj(z)
            h, c = hc.chunk(2, dim=1)
            states.append((h, c))
        return states


# ============================================================
# 3. 主模型
# ============================================================

class SpatioTemporalPredictor(nn.Module):
    """
    时空预测模型（1步输入 → 35步输出）。

    工作流程：
      1. 空间编码器将初始帧编码到隐空间
      2. 初始状态生成器将编码特征转化为 ConvLSTM 各层初始状态（非零初始化）
      3. 解码循环：逐步自回归生成 35 个预测帧
         - 每步：编码当前帧 → ConvLSTM 更新 → 自注意力回顾历史 → 空间解码
         - 残差连接：预测 = 解码输出 + 上一帧
      4. Teacher forcing 可选（训练时）
    """

    def __init__(
        self,
        in_channels: int = 140,   # 35×4（动态1 + 静态3）
        out_channels: int = 35,
        hidden_channels: int = 64,
        latent_channels: int = 48,
        num_layers: int = 2,
        pred_steps: int = 35,
        use_attention: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.pred_steps = pred_steps
        self.use_attention = use_attention

        self.init_encoder = SpatialEncoder(in_channels, latent_channels)
        self.state_gen = InitialStateGenerator(latent_channels, hidden_channels, num_layers)
        self.frame_encoder = SpatialEncoder(out_channels, latent_channels)

        self.lstm_cells = nn.ModuleList()
        for i in range(num_layers):
            c_in = latent_channels if i == 0 else hidden_channels
            self.lstm_cells.append(ConvLSTMCell(c_in, hidden_channels, kernel_size=3))

        self.layer_norms = nn.ModuleList(
            [get_group_norm(hidden_channels) for _ in range(num_layers)]
        )

        if use_attention:
            self.self_attn = DecoderSelfAttention(hidden_channels)

        self.decoder = SpatialDecoder(hidden_channels, out_channels)

        self.residual_proj = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x0, targets=None, teacher_forcing_ratio=0.5):
        B, C, H, W = x0.shape
        device = x0.device

        z0 = self.init_encoder(x0)
        states = self.state_gen(z0)

        predictions = []
        past_hidden = []

        prev_frame = self.residual_proj(x0)

        for t in range(self.pred_steps):
            z = self.frame_encoder(prev_frame)

            layer_input = z
            new_states = []
            for i, (cell, norm) in enumerate(zip(self.lstm_cells, self.layer_norms)):
                h, c = cell(layer_input, states[i])
                h = norm(h)
                new_states.append((h, c))
                layer_input = h
            states = new_states

            top_h = states[-1][0]

            if self.use_attention and len(past_hidden) > 0:
                past_tensor = torch.stack(past_hidden, dim=1)
                top_h = self.self_attn(top_h, past_tensor)

            past_hidden.append(states[-1][0])

            decoded = self.decoder(top_h)
            pred = decoded + prev_frame
            predictions.append(pred)

            if targets is not None and torch.rand(1).item() < teacher_forcing_ratio:
                prev_frame = targets[:, t]
            else:
                prev_frame = pred.detach()

        return torch.stack(predictions, dim=1)

    @torch.no_grad()
    def predict(self, x0, steps=None):
        """推理模式：完全自回归"""
        self.eval()
        orig = self.pred_steps
        if steps is not None:
            self.pred_steps = steps
        out = self.forward(x0, targets=None, teacher_forcing_ratio=0.0)
        self.pred_steps = orig
        return out


# ============================================================
# 4. 训练器
# ============================================================

class Trainer:
    """
    训练器：
      - Scheduled Sampling：teacher forcing 比率随 epoch 线性衰减
      - 混合损失：MSE + 时间梯度损失 + MAE
      - 余弦退火学习率
      - 梯度裁剪 + 早停
    """

    def __init__(
        self,
        model: SpatioTemporalPredictor,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        tf_start: float = 1.0,
        tf_end: float = 0.0,
        tf_decay_epochs: int = 80,
        temporal_loss_weight: float = 0.1,
        mae_weight: float = 0.05,
        device: str = "auto",
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.grad_clip = grad_clip
        self.tf_start = tf_start
        self.tf_end = tf_end
        self.tf_decay_epochs = tf_decay_epochs
        self.temporal_loss_weight = temporal_loss_weight
        self.mae_weight = mae_weight

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        n_params = sum(p.numel() for p in model.parameters())
        print(f"[训练器] 设备: {self.device}")
        print(f"[训练器] 模型参数量: {n_params:,}")

    def _get_tf_ratio(self, epoch, max_epochs):
        decay_epochs = min(self.tf_decay_epochs, max_epochs)
        if epoch >= decay_epochs:
            return self.tf_end
        return self.tf_start - (self.tf_start - self.tf_end) * epoch / decay_epochs

    def _compute_loss(self, pred, target):
        mse = F.mse_loss(pred, target)
        mae = F.l1_loss(pred, target)

        if self.temporal_loss_weight > 0 and pred.shape[1] > 1:
            pred_diff = pred[:, 1:] - pred[:, :-1]
            target_diff = target[:, 1:] - target[:, :-1]
            temporal_loss = F.mse_loss(pred_diff, target_diff)
        else:
            temporal_loss = torch.tensor(0.0, device=pred.device)

        total = mse + self.temporal_loss_weight * temporal_loss + self.mae_weight * mae
        return total, mse, temporal_loss, mae

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        epochs: int = 100,
        save_dir: str = "./checkpoints",
        patience: int = 20,
    ):
        os.makedirs(save_dir, exist_ok=True)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-6
        )

        best_val_loss = float("inf")
        patience_counter = 0
        history = {
            "epoch": [],
            "train_loss": [], "val_loss": [],
            "train_mse": [], "val_mse": [],
            "train_temporal_loss": [], "train_mae": [],
            "tf_ratio": [], "lr": [],
        }

        for epoch in range(1, epochs + 1):
            tf_ratio = self._get_tf_ratio(epoch - 1, epochs)

            # --- 训练 ---
            self.model.train()
            train_losses, train_mses = [], []
            train_temporal_losses, train_maes = [], []

            for x0, target_seq in train_loader:
                x0 = x0.to(self.device)
                target_seq = target_seq.to(self.device)

                pred_seq = self.model(
                    x0, targets=target_seq, teacher_forcing_ratio=tf_ratio
                )
                total, mse, temp, mae = self._compute_loss(pred_seq, target_seq)

                self.optimizer.zero_grad()
                total.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                train_losses.append(total.item())
                train_mses.append(mse.item())
                train_temporal_losses.append(temp.item())
                train_maes.append(mae.item())

            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            avg_train       = np.mean(train_losses)
            avg_train_mse   = np.mean(train_mses)
            avg_train_temp  = np.mean(train_temporal_losses)
            avg_train_mae   = np.mean(train_maes)

            # --- 验证（纯自回归）---
            avg_val     = float("nan")
            avg_val_mse = float("nan")
            if val_loader is not None:
                self.model.eval()
                val_losses, val_mses = [], []
                with torch.no_grad():
                    for x0, target_seq in val_loader:
                        x0 = x0.to(self.device)
                        target_seq = target_seq.to(self.device)
                        pred_seq = self.model(
                            x0, targets=None, teacher_forcing_ratio=0.0
                        )
                        total, mse, _, _ = self._compute_loss(pred_seq, target_seq)
                        val_losses.append(total.item())
                        val_mses.append(mse.item())

                avg_val     = np.mean(val_losses)
                avg_val_mse = np.mean(val_mses)

                if avg_val < best_val_loss:
                    best_val_loss = avg_val
                    patience_counter = 0
                    torch.save({
                        "epoch": epoch,
                        "model_state": self.model.state_dict(),
                        "optimizer_state": self.optimizer.state_dict(),
                        "val_loss": best_val_loss,
                    }, os.path.join(save_dir, "best_model.pt"))
                else:
                    patience_counter += 1

            # --- 记录历史 ---
            history["epoch"].append(epoch)
            history["train_loss"].append(avg_train)
            history["val_loss"].append(avg_val)
            history["train_mse"].append(avg_train_mse)
            history["val_mse"].append(avg_val_mse)
            history["train_temporal_loss"].append(avg_train_temp)
            history["train_mae"].append(avg_train_mae)
            history["tf_ratio"].append(tf_ratio)
            history["lr"].append(lr)

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train: {avg_train:.6f} (MSE {avg_train_mse:.6f}) | "
                f"Val: {avg_val:.6f} (MSE {avg_val_mse:.6f}) | "
                f"TF: {tf_ratio:.2f} | LR: {lr:.2e} | "
                f"Pat: {patience_counter}/{patience}"
            )

            if patience_counter >= patience:
                print(f"[早停] 验证损失 {patience} 个 epoch 未改善，停止训练。")
                break

        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "history": history,
        }, os.path.join(save_dir, "final_model.pt"))

        print(f"\n[完成] 最优验证损失: {best_val_loss:.6f}")
        return history


# ============================================================
# 5. 可视化与数据导出工具
# ============================================================

def save_training_history_excel(history: dict, save_path: str = "training_history.xlsx"):
    """
    将训练历史保存为 Excel 文件。

    Sheet 说明：
      - 「训练历史」：每个 epoch 的完整损失记录
      - 「统计摘要」：各指标的最小/最大/均值/标准差
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("[导出] openpyxl 未安装，请执行 pip install openpyxl。跳过 Excel 导出。")
        return

    wb = openpyxl.Workbook()

    # ── 样式定义 ────────────────────────────────────────────────
    HEADER_FONT  = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    HEADER_FILL  = PatternFill("solid", start_color="2F4F7F")
    DATA_FONT    = Font(name="Arial", size=10)
    BEST_FILL    = PatternFill("solid", start_color="D5E8D4")
    CENTER_ALIGN = Alignment(horizontal="center", vertical="center")
    LEFT_ALIGN   = Alignment(horizontal="left",   vertical="center")
    thin_side    = Side(style="thin", color="CCCCCC")
    THIN_BORDER  = Border(left=thin_side, right=thin_side,
                          top=thin_side, bottom=thin_side)

    # ── Sheet 1：训练历史 ────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "训练历史"

    columns = [
        ("Epoch",               "epoch",               "0",        12),
        ("Train Total Loss",    "train_loss",          "0.000000", 16),
        ("Train MSE",           "train_mse",           "0.000000", 14),
        ("Train Temporal Loss", "train_temporal_loss", "0.000000", 18),
        ("Train MAE",           "train_mae",           "0.000000", 14),
        ("Val Total Loss",      "val_loss",            "0.000000", 16),
        ("Val MSE",             "val_mse",             "0.000000", 14),
        ("TF Ratio",            "tf_ratio",            "0.0000",   12),
        ("Learning Rate",       "lr",                  "0.00E+00", 14),
    ]

    for col_idx, (header, _, _, width) in enumerate(columns, start=1):
        cell = ws1.cell(row=1, column=col_idx, value=header)
        cell.font      = HEADER_FONT
        cell.fill      = HEADER_FILL
        cell.alignment = CENTER_ALIGN
        cell.border    = THIN_BORDER
        ws1.column_dimensions[get_column_letter(col_idx)].width = width
    ws1.row_dimensions[1].height = 20

    val_losses = history.get("val_loss", [])
    valid_vals = [(i, v) for i, v in enumerate(val_losses)
                  if v is not None and not (isinstance(v, float) and np.isnan(v))]
    best_epoch_idx = min(valid_vals, key=lambda x: x[1])[0] if valid_vals else -1

    n_epochs = len(history["epoch"])
    for row_idx in range(n_epochs):
        is_best = (row_idx == best_epoch_idx)
        for col_idx, (_, key, fmt, _) in enumerate(columns, start=1):
            val = history.get(key, [None] * n_epochs)[row_idx]
            if isinstance(val, float) and np.isnan(val):
                val = ""
            cell = ws1.cell(row=row_idx + 2, column=col_idx, value=val)
            cell.font      = DATA_FONT
            cell.alignment = CENTER_ALIGN
            cell.border    = THIN_BORDER
            if is_best:
                cell.fill = BEST_FILL
            if val != "" and col_idx > 1:
                cell.number_format = fmt

    ws1.freeze_panes = "A2"

    # ── Sheet 2：统计摘要 ────────────────────────────────────────
    ws2 = wb.create_sheet("统计摘要")

    stat_keys = [
        ("Train Total Loss",    "train_loss"),
        ("Train MSE",           "train_mse"),
        ("Train Temporal Loss", "train_temporal_loss"),
        ("Train MAE",           "train_mae"),
        ("Val Total Loss",      "val_loss"),
        ("Val MSE",             "val_mse"),
    ]
    stat_headers = ["指标", "最小值", "最大值", "均值", "标准差", "最终值"]
    stat_widths  = [22, 12, 12, 12, 12, 12]

    for col_idx, (hdr, width) in enumerate(zip(stat_headers, stat_widths), start=1):
        cell = ws2.cell(row=1, column=col_idx, value=hdr)
        cell.font      = HEADER_FONT
        cell.fill      = HEADER_FILL
        cell.alignment = CENTER_ALIGN
        cell.border    = THIN_BORDER
        ws2.column_dimensions[get_column_letter(col_idx)].width = width

    for row_idx, (label, key) in enumerate(stat_keys, start=2):
        vals = [v for v in history.get(key, [])
                if v is not None and not (isinstance(v, float) and np.isnan(v))]
        arr = np.array(vals, dtype=float) if vals else np.array([])
        row_data = [
            label,
            float(arr.min())  if arr.size else "",
            float(arr.max())  if arr.size else "",
            float(arr.mean()) if arr.size else "",
            float(arr.std())  if arr.size else "",
            float(arr[-1])    if arr.size else "",
        ]
        for col_idx, val in enumerate(row_data, start=1):
            cell = ws2.cell(row=row_idx, column=col_idx, value=val)
            cell.font      = DATA_FONT
            cell.alignment = CENTER_ALIGN if col_idx > 1 else LEFT_ALIGN
            cell.border    = THIN_BORDER
            if col_idx > 1 and val != "":
                cell.number_format = "0.000000"

    wb.save(save_path)
    print(f"[导出] 训练历史已保存至 {save_path}")
    print(f"        共 {n_epochs} 个 epoch，包含「训练历史」和「统计摘要」两个 Sheet。")


def save_prediction_images(
    model,
    dataset,
    sample_idx: int = 0,
    pred_steps: int = 35,
    n_channels: int = 35,
    save_dir: str = "./prediction_plots",
    device: str = "cpu",
):
    """
    对每个时间步（1~pred_steps）× 每个通道（0~n_channels-1）分别保存三张图：
      - ch{CC}_gt.png    → 真实值（Ground Truth）
      - ch{CC}_pred.png  → 预测值（Prediction）
      - ch{CC}_error.png → 绝对误差（|GT - Pred|）

    色彩范围策略：
      GT / Pred  : 每通道跨所有时间步联合 min/max（两图共用，色阶一致可对比）
      |Error|    : 每张图独立使用自身的实际 min/max（充分利用色彩空间显示细节）

    目录结构：
      save_dir/
        t01/ch00_gt.png, ch00_pred.png, ch00_error.png, ch01_gt.png, ...
        t02/...
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[可视化] matplotlib 未安装，跳过绘图。")
        return

    os.makedirs(save_dir, exist_ok=True)

    # ── 推理 ──────────────────────────────────────────────────────
    model.eval()
    x0, target_seq = dataset[sample_idx]
    x0_dev   = x0.unsqueeze(0).to(device)
    pred_seq = model.predict(x0_dev).cpu().squeeze(0)   # [T, C, H, W]
    # target_seq: [T, C, H, W]

    # ── 反归一化 ──────────────────────────────────────────────────
    if dataset.normalize:
        mean = dataset.temporal_mean.squeeze(1).cpu()   # [1, C, 1, 1]
        std  = dataset.temporal_std.squeeze(1).cpu()
        target_seq = target_seq * std + mean
        pred_seq   = pred_seq   * std + mean

    # ── GT/Pred：每通道跨所有时间步联合取极值，保证两图色阶一致 ──
    ch_vmin = torch.zeros(n_channels)
    ch_vmax = torch.zeros(n_channels)

    for ch in range(n_channels):
        combined = torch.cat([
            target_seq[:, ch].reshape(-1),
            pred_seq[:, ch].reshape(-1),
        ])
        ch_vmin[ch] = combined.min().item()
        ch_vmax[ch] = combined.max().item()
        if ch_vmax[ch] == ch_vmin[ch]:
            ch_vmax[ch] = ch_vmin[ch] + 1e-6

    print(f"[可视化] GT/Pred 色彩范围（各通道均值）：")
    print(f"         vmin: {ch_vmin.mean():.4f}  vmax: {ch_vmax.mean():.4f}")
    print(f"[可视化] 误差色彩范围：每张图独立使用自身的实际 min/max")

    DATA_CMAP = "RdBu_r"
    ERR_CMAP  = "Reds"

    target_seq_np = target_seq.numpy()   # [T, C, H, W]
    pred_seq_np   = pred_seq.numpy()

    total_images = pred_steps * n_channels * 3
    saved_count  = 0

    for t in range(pred_steps):
        t_label = f"t{t + 1:02d}"
        t_dir   = os.path.join(save_dir, t_label)
        os.makedirs(t_dir, exist_ok=True)

        for ch in range(n_channels):
            gt  = target_seq_np[t, ch]          # [H, W]
            pr  = pred_seq_np[t, ch]
            err = np.abs(pr - gt)

            ch_label = f"ch{ch:02d}"
            vmin = ch_vmin[ch].item()
            vmax = ch_vmax[ch].item()

            # 误差图：当前这张图（当前 t、当前 ch）自身的实际 min/max
            this_emin = float(err.min())
            this_emax = float(err.max())
            if this_emax == this_emin:
                this_emax = this_emin + 1e-6

            # —— Ground Truth ——————————————————————————————————————
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(gt, cmap=DATA_CMAP, vmin=vmin, vmax=vmax)
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(t_dir, f"{ch_label}_gt.png"),
                        dpi=300, bbox_inches="tight")
            plt.close()
            saved_count += 1

            # —— Prediction ————————————————————————————————————————
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(pr, cmap=DATA_CMAP, vmin=vmin, vmax=vmax)
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(t_dir, f"{ch_label}_pred.png"),
                        dpi=300, bbox_inches="tight")
            plt.close()
            saved_count += 1

            # —— Absolute Error（每张图独立 min/max）—————————————————
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(err, cmap=ERR_CMAP, vmin=this_emin, vmax=this_emax)
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(t_dir, f"{ch_label}_error.png"),
                        dpi=300, bbox_inches="tight")
            plt.close()
            saved_count += 1

        print(f"[可视化] t={t+1:02d} 完成，已保存 {n_channels * 3} 张图 → {t_dir}/")

    print(f"\n[可视化] 全部完成。共保存 {saved_count}/{total_images} 张图。")
    print(f"         输出目录: {os.path.abspath(save_dir)}/")
    print(f"         目录结构: {save_dir}/t{{01-{pred_steps:02d}}}/ch{{00-{n_channels-1:02d}}}_{{gt|pred|error}}.png")


# ============================================================
# 6. 主程序入口
# ============================================================

def main():
    """
    完整的训练流程。

    数据拆分逻辑：
      原始 [N, 36, 35, 67, 73]
        → 输入: 第 1 步   [N, 35, 67, 73]      (时间步 0)
        → 目标: 后 35 步  [N, 35, 35, 67, 73]   (时间步 1-35)

    静态场三分支输入：
      渗透率: [N, 35, 67, 73]  ← ./perm_processed/all_perm_samples.pt
      孔隙度: [N, 35, 67, 73]  ← ./por_processed/all_por_samples.pt
      第三场: [N, 35, 67, 73]  ← ./third_processed/all_third_samples.pt
      拼接后输入通道: 35 (时间) + 35 (渗透率) + 35 (孔隙度) + 35 (第三场) = 140
    """

    # -------------------- 配置 --------------------
    TEMPORAL_PATH = "./effstr_pmin_samples.pt"

    STATIC_PATHS = [
        "./perm_processed/all_perm_samples.pt",    # 第一静态场：渗透率
        "./por_processed/all_por_samples.pt",       # 第二静态场：孔隙度
        "./features.pt",                           # 第三静态场：← 修改此路径
    ]
    STATIC_NAMES = [
        "渗透率",
        "孔隙度",
        "第三场",   # ← 改为你的字段名，例如 "饱和度"、"压力场" 等
    ]
    USE_STATIC = True

    PRED_STEPS      = 35
    BATCH_SIZE      = 4
    EPOCHS          = 300
    LR              = 5e-4
    HIDDEN_CHANNELS = 64
    LATENT_CHANNELS = 48
    NUM_LAYERS      = 2
    TRAIN_RATIO     = 0.8
    PATIENCE        = 30
    TF_START        = 1.0
    TF_END          = 0.0
    TF_DECAY_EPOCHS = 100

    # -------------------- 过滤存在的静态场路径 --------------------
    valid_static_paths = []
    valid_static_names = []
    for p, n in zip(STATIC_PATHS, STATIC_NAMES):
        if os.path.exists(p):
            valid_static_paths.append(p)
            valid_static_names.append(n)
            print(f"[配置] 找到静态场: {n} → {p}")
        else:
            print(f"[配置] 静态场不存在，跳过: {n} → {p}")

    # -------------------- 加载数据 --------------------
    if os.path.exists(TEMPORAL_PATH):
        dataset = SpatioTemporalDataset(
            temporal_path=TEMPORAL_PATH,
            static_paths=valid_static_paths if USE_STATIC else None,
            static_names=valid_static_names if USE_STATIC else None,
            use_static=USE_STATIC,
            normalize=True,
            pred_steps=PRED_STEPS,
        )
    else:
        print("未找到数据文件，生成模拟数据进行演示...")
        N_FAKE = 20
        fake_temporal = torch.randn(N_FAKE, 36, 35, 67, 73)
        torch.save(fake_temporal, TEMPORAL_PATH)
        if USE_STATIC:
            for p, n in zip(STATIC_PATHS, STATIC_NAMES):
                os.makedirs(os.path.dirname(p) if os.path.dirname(p) else ".", exist_ok=True)
                fake_static = torch.randn(N_FAKE, 35, 67, 73)
                torch.save(fake_static, p)
                print(f"[模拟] 生成{n}模拟数据: {p}")
            valid_static_paths = STATIC_PATHS
            valid_static_names = STATIC_NAMES

        dataset = SpatioTemporalDataset(
            temporal_path=TEMPORAL_PATH,
            static_paths=valid_static_paths if USE_STATIC else None,
            static_names=valid_static_names if USE_STATIC else None,
            use_static=USE_STATIC,
            normalize=True,
            pred_steps=PRED_STEPS,
        )

    # -------------------- 划分数据集 --------------------
    n_train = int(len(dataset) * TRAIN_RATIO)
    n_val   = len(dataset) - n_train
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    print(f"\n[数据] 训练集: {n_train} 样本, 验证集: {n_val} 样本")

    # -------------------- 确定输入通道数 --------------------
    sample_x, sample_y = dataset[0]
    actual_in_channels = sample_x.shape[0]

    channel_desc = "原始35"
    if dataset.use_static:
        for i, name in enumerate(valid_static_names):
            ch = dataset.statics[i].shape[1]
            channel_desc += f" + {name}{ch}"
    print(f"[模型] 输入通道数: {actual_in_channels}（{channel_desc}）")

    # -------------------- 创建模型 --------------------
    model = SpatioTemporalPredictor(
        in_channels=actual_in_channels,
        out_channels=35,
        hidden_channels=HIDDEN_CHANNELS,
        latent_channels=LATENT_CHANNELS,
        num_layers=NUM_LAYERS,
        pred_steps=PRED_STEPS,
        use_attention=True,
    )

    # -------------------- 训练 --------------------
    trainer = Trainer(
        model=model,
        lr=LR,
        weight_decay=1e-4,
        grad_clip=1.0,
        tf_start=TF_START,
        tf_end=TF_END,
        tf_decay_epochs=TF_DECAY_EPOCHS,
        temporal_loss_weight=0.1,
        mae_weight=0.05,
    )

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        save_dir="./checkpoints1",
        patience=PATIENCE,
    )

    # -------------------- ① 保存损失到 Excel --------------------
    save_training_history_excel(history, save_path="training_history1.xlsx")

    # -------------------- ② 预测图：每步每通道单独保存 --------------------
    save_prediction_images(
        model=model,
        dataset=dataset,
        sample_idx=0,
        pred_steps=PRED_STEPS,
        n_channels=35,
        save_dir="./prediction_plots1",
        device=trainer.device,
    )

    # -------------------- 推理示例 --------------------
    print("\n" + "=" * 50)
    print("推理示例")
    print("=" * 50)

    model.eval()
    x0, gt_seq = dataset[0]
    x0_dev     = x0.unsqueeze(0).to(trainer.device)
    gt_seq_dev = gt_seq.unsqueeze(0).to(trainer.device)

    pred_seq = model.predict(x0_dev)

    print(f"输入形状:      {x0_dev.shape}")
    print(f"预测输出形状:  {pred_seq.shape}")
    print(f"真实目标形状:  {gt_seq_dev.shape}")

    mse = F.mse_loss(pred_seq, gt_seq_dev).item()
    mae = F.l1_loss(pred_seq, gt_seq_dev).item()
    print(f"整体 MSE: {mse:.6f}")
    print(f"整体 MAE: {mae:.6f}")

    print("\n逐时间步 MSE:")
    for t in range(PRED_STEPS):
        step_mse = F.mse_loss(pred_seq[:, t], gt_seq_dev[:, t]).item()
        print(f"  t={t+1:2d}: MSE={step_mse:.6f}")

    print("\n逐通道 MSE（部分）:")
    for ch in [0, 5, 10, 15, 20, 25, 30, 34]:
        ch_mse = F.mse_loss(pred_seq[:, :, ch], gt_seq_dev[:, :, ch]).item()
        print(f"  channel={ch:2d}: {ch_mse:.6f}")


if __name__ == "__main__":
    main()

