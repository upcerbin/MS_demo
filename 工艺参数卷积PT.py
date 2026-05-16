import torch
import torch.nn as nn
import torch.nn.functional as F


class TabularToCNN(nn.Module):
    """
    将表格数据 (B, 14) 通过 CNN 变换为 (B, 35, 67, 73) 的特征图。

    网络结构：
      1. 全连接层：14 → 16×4×4
      2. Reshape：(B, 256) → (B, 16, 4, 4)
      3. ConvTranspose2d × 4：逐步上采样到 (B, 35, 64, 64)
      4. F.interpolate：精确调整空间尺寸到 (67, 73)
    """

    def __init__(self):
        super().__init__()

        # ── 全连接映射 ──────────────────────────────────────────────────────────
        self.fc      = nn.Linear(14, 16 * 4 * 4)   # 14 → 256
        self.bn_fc   = nn.BatchNorm1d(16 * 4 * 4)

        # ── 反卷积上采样 ─────────────────────────────────────────────────────────
        # ConvTranspose2d(in, out, kernel, stride, padding)
        # 每层空间尺寸 × 2（stride=2, kernel=4, padding=1）
        self.deconv1 = nn.ConvTranspose2d(16,  128, 4, 2, 1)   # (4,4)  → (8,8)
        self.bn1     = nn.BatchNorm2d(128)

        self.deconv2 = nn.ConvTranspose2d(128, 64,  4, 2, 1)   # (8,8)  → (16,16)
        self.bn2     = nn.BatchNorm2d(64)

        self.deconv3 = nn.ConvTranspose2d(64,  64,  4, 2, 1)   # (16,16) → (32,32)
        self.bn3     = nn.BatchNorm2d(64)

        self.deconv4 = nn.ConvTranspose2d(64,  35,  4, 2, 1)   # (32,32) → (64,64)
        self.bn4     = nn.BatchNorm2d(35)

        # 最终通过插值精确还原到目标尺寸 (67, 73)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 14)
        x = F.relu(self.bn_fc(self.fc(x)))           # (B, 256)
        x = x.view(x.size(0), 16, 4, 4)              # (B, 16, 4, 4)

        x = F.relu(self.bn1(self.deconv1(x)))         # (B, 128, 8, 8)
        x = F.relu(self.bn2(self.deconv2(x)))         # (B, 64,  16, 16)
        x = F.relu(self.bn3(self.deconv3(x)))         # (B, 64,  32, 32)
        x = F.relu(self.bn4(self.deconv4(x)))         # (B, 35,  64, 64)

        # 双线性插值精确对齐到目标空间尺寸
        x = F.interpolate(x, size=(67, 73),
                          mode='bilinear', align_corners=False)   # (B, 35, 67, 73)
        return x


def main():
    torch.manual_seed(42)

    # ── 从 参数表.xlsx 读取数据（第一行表头，2-101 行为样本）────────────────────
    import pandas as pd

    df = pd.read_excel("参数表.xlsx", header=0)   # 第一行自动作为表头
    df = df.iloc[:100, :14]                        # 取前 100 行、前 14 列

    input_data = torch.tensor(df.values, dtype=torch.float32)
    print(f"从 参数表.xlsx 读取完毕，形状：{input_data.shape}")

    # ── 构建并推理 ──────────────────────────────────────────────────────────────
    model = TabularToCNN()
    model.eval()

    with torch.no_grad():
        output = model(input_data)

    # ── 确保 float32 ────────────────────────────────────────────────────────────
    output = output.to(torch.float32)

    print(f"输出形状：{output.shape}")            # 期望 torch.Size([100, 35, 67, 73])
    print(f"数据类型：{output.dtype}")            # 期望 torch.float32
    print(f"数值范围：[{output.min():.4f}, {output.max():.4f}]")

    # ── 验证形状 ────────────────────────────────────────────────────────────────
    assert output.shape == (100, 35, 67, 73), \
        f"形状不符！实际为 {output.shape}"
    assert output.dtype == torch.float32, \
        f"数据类型不符！实际为 {output.dtype}"

    # ── 保存为 .pt 文件 ──────────────────────────────────────────────────────────
    save_path = "features.pt"
    torch.save(output, save_path)
    print(f"\n✅ 已保存至 {save_path}")

    # ── 验证读取 ────────────────────────────────────────────────────────────────
    loaded = torch.load(save_path, weights_only=True)
    print(f"验证加载后形状：{loaded.shape}，类型：{loaded.dtype}")


if __name__ == "__main__":
    main()
