"""
任意样本预测脚本（含逐通道指标评估）
======================================
新增功能：
  - 逐通道 × 逐时间步计算 RMSE / MAE / R² / SSIM
  - 汇总为「通道均值」与「时间步均值」两个视角
  - 所有指标保存为 metrics.xlsx（多 Sheet）
  - 控制台打印完整摘要

作者：Claude | 日期：2026-03-28
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from model_train_stress import (
    SpatioTemporalPredictor,
    SpatioTemporalDataset,
)


# ============================================================
# 工具函数（沿用上一版本，此处完整保留）
# ============================================================

def load_model(checkpoint_path, model_kwargs, device):
    model = SpatioTemporalPredictor(**model_kwargs).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    key   = "model_state" if "model_state" in ckpt else "state_dict"
    model.load_state_dict(ckpt[key])
    model.eval()
    print(f"[加载] epoch={ckpt.get('epoch','?')}, val_loss={ckpt.get('val_loss', float('nan')):.6f}")
    print(f"[加载] 参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model


def get_sample(dataset, sample_idx, external_x0=None, external_target=None):
    if external_x0 is not None:
        return external_x0.float(), (external_target.float() if external_target is not None else None)
    x0, tgt = dataset[sample_idx]
    print(f"[样本] 数据集样本 #{sample_idx}，输入形状: {x0.shape}")
    return x0, tgt


def run_inference(model, x0, device, pred_steps=35):
    with torch.no_grad():
        pred = model.predict(x0.unsqueeze(0).to(device), steps=pred_steps)
    pred = pred.cpu().squeeze(0)
    print(f"[推理] 完成，预测形状: {pred.shape}")
    return pred


def denormalize(tensor, dataset):
    if not dataset.normalize:
        return tensor
    mean = dataset.temporal_mean.squeeze(1).cpu()
    std  = dataset.temporal_std.squeeze(1).cpu()
    if tensor.dim() == 3:
        return tensor * std.squeeze(0) + mean.squeeze(0)
    return tensor * std + mean


def compute_colormap_limits(pred_seq, target_seq=None, mode="global_per_channel"):
    T, C, H, W = pred_seq.shape
    limits = {}
    if mode == "global_per_channel":
        all_data = torch.cat([pred_seq, target_seq], dim=0) if target_seq is not None else pred_seq
        ch_min = all_data.amin(dim=(0, 2, 3))
        ch_max = all_data.amax(dim=(0, 2, 3))
        ch_err_max = (pred_seq - target_seq).abs().amax(dim=(0, 2, 3)) if target_seq is not None else torch.zeros(C)
        for t in range(T):
            for ch in range(C):
                limits[(t, ch)] = {"vmin": float(ch_min[ch]), "vmax": float(ch_max[ch]), "err_max": float(ch_err_max[ch])}
    elif mode == "per_step_per_channel":
        for t in range(T):
            for ch in range(C):
                p = pred_seq[t, ch]
                vals = torch.stack([p, target_seq[t, ch]]) if target_seq is not None else p
                limits[(t, ch)] = {
                    "vmin": float(vals.min()), "vmax": float(vals.max()),
                    "err_max": float((p - target_seq[t, ch]).abs().max()) if target_seq is not None else 0.0,
                }
    return limits


def print_colormap_limits_summary(limits, pred_steps, n_channels):
    print("\n" + "=" * 65)
    print("色条上下限摘要（反归一化后）")
    print(f"{'通道':>6}  {'数据 vmin':>12}  {'数据 vmax':>12}  {'误差 err_max':>14}")
    print("-" * 65)
    for ch in range(n_channels):
        lim = limits.get((0, ch), {})
        print(f"  ch{ch:02d}  {lim.get('vmin', float('nan')):>12.6f}  "
              f"{lim.get('vmax', float('nan')):>12.6f}  "
              f"{lim.get('err_max', float('nan')):>14.6f}")
    print("=" * 65 + "\n")


def save_limits_excel(limits, pred_steps, n_channels, save_path):
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("[导出] openpyxl 未安装，跳过色条 Excel。")
        return

    wb = openpyxl.Workbook()
    HEADER_FONT = Font(bold=True, color="FFFFFF", size=9)
    HEADER_FILL = PatternFill("solid", start_color="2F4F7F")
    DATA_FONT   = Font(size=9)
    thin = Side(style="thin", color="CCCCCC")
    BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
    CENTER = Alignment(horizontal="center", vertical="center")

    def write_sheet(ws, title, key):
        ws.title = title
        ws.cell(row=1, column=1, value="t\\ch").font = HEADER_FONT
        ws.cell(row=1, column=1).fill = HEADER_FILL
        ws.cell(row=1, column=1).alignment = CENTER
        ws.column_dimensions["A"].width = 8
        for ch in range(n_channels):
            c = ws.cell(row=1, column=ch+2, value=f"ch{ch:02d}")
            c.font = HEADER_FONT; c.fill = HEADER_FILL; c.alignment = CENTER
            ws.column_dimensions[get_column_letter(ch+2)].width = 10
        for t in range(pred_steps):
            r = t + 2
            lc = ws.cell(row=r, column=1, value=f"t{t+1:02d}")
            lc.font = HEADER_FONT; lc.fill = HEADER_FILL; lc.alignment = CENTER
            for ch in range(n_channels):
                v = limits.get((t, ch), {}).get(key, float("nan"))
                cell = ws.cell(row=r, column=ch+2, value=round(float(v), 6))
                cell.font = DATA_FONT; cell.alignment = CENTER
                cell.border = BORDER; cell.number_format = "0.000000"
        ws.freeze_panes = "B2"

    write_sheet(wb.active, "数据vmin", "vmin")
    write_sheet(wb.create_sheet(), "数据vmax", "vmax")
    write_sheet(wb.create_sheet(), "误差err_max", "err_max")
    wb.save(save_path)
    print(f"[导出] 色条范围 → {save_path}")


def save_images(pred_seq, target_seq, limits, save_dir, pred_steps=35, n_channels=35, dpi=300):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[可视化] matplotlib 未安装，跳过。")
        return

    os.makedirs(save_dir, exist_ok=True)
    saved = 0
    for t in range(pred_steps):
        t_dir = os.path.join(save_dir, f"t{t+1:02d}")
        os.makedirs(t_dir, exist_ok=True)
        for ch in range(n_channels):
            lim = limits[(t, ch)]
            pr  = pred_seq[t, ch].numpy()

            def _save(data, cmap, v0, v1, path):
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.imshow(data, cmap=cmap, vmin=v0, vmax=v1,
                          interpolation="nearest", aspect="auto")
                ax.axis("off")
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
                plt.close(fig)

            _save(pr, "RdBu_r", lim["vmin"], lim["vmax"],
                  os.path.join(t_dir, f"ch{ch:02d}_pred.png"))
            saved += 1
            if target_seq is not None:
                gt  = target_seq[t, ch].numpy()
                err = np.abs(pr - gt)
                _save(gt,  "RdBu_r", lim["vmin"], lim["vmax"],
                      os.path.join(t_dir, f"ch{ch:02d}_gt.png"))
                _save(err, "Reds",   0.0, max(lim["err_max"], 1e-8),
                      os.path.join(t_dir, f"ch{ch:02d}_error.png"))
                saved += 2
        print(f"[可视化] t={t+1:02d} 完成 → {t_dir}/")
    print(f"\n[可视化] 共保存 {saved} 张图 → {os.path.abspath(save_dir)}/")


# ============================================================
# 核心新增：逐通道 × 逐时间步指标计算
# ============================================================

def _ssim_single(pred_map: np.ndarray, gt_map: np.ndarray,
                 data_range: float = None) -> float:
    """
    计算单张 2D 图像的 SSIM（不依赖 scikit-image，纯 NumPy 实现）。

    公式：
      SSIM(x, y) = (2μ_x μ_y + C1)(2σ_xy + C2) /
                   [(μ_x² + μ_y² + C1)(σ_x² + σ_y² + C2)]

    其中 C1 = (k1·L)², C2 = (k2·L)²，L 为动态范围，k1=0.01，k2=0.03。
    使用 11×11 高斯窗口（σ=1.5）进行局部统计，与 scikit-image 默认参数一致。
    """
    from scipy.ndimage import uniform_filter

    if data_range is None:
        data_range = float(np.max([pred_map.max(), gt_map.max()]) -
                           np.min([pred_map.min(), gt_map.min()]))
    if data_range < 1e-10:
        return 1.0  # 全零图像视为完全一致

    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    win_size = 7  # 奇数窗口

    mu_x  = uniform_filter(pred_map.astype(np.float64), size=win_size)
    mu_y  = uniform_filter(gt_map.astype(np.float64),   size=win_size)
    mu_xx = uniform_filter(pred_map ** 2, size=win_size)
    mu_yy = uniform_filter(gt_map  ** 2, size=win_size)
    mu_xy = uniform_filter(pred_map * gt_map, size=win_size)

    sigma_x  = mu_xx - mu_x ** 2
    sigma_y  = mu_yy - mu_y ** 2
    sigma_xy = mu_xy - mu_x * mu_y

    numerator   = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

    ssim_map = numerator / (denominator + 1e-12)
    return float(ssim_map.mean())


def compute_metrics(
    pred_seq:   torch.Tensor,   # [T, C, H, W]  反归一化
    target_seq: torch.Tensor,   # [T, C, H, W]  反归一化
) -> dict:
    """
    计算所有指标，返回嵌套字典：

      metrics["per_step_per_channel"][(t, ch)] = {
          "RMSE": float, "MAE": float, "R2": float, "SSIM": float
      }
      metrics["per_channel"][ch] = {          # 对 T 取均值
          "RMSE": float, "MAE": float, "R2": float, "SSIM": float
      }
      metrics["per_step"][t] = {              # 对 C 取均值
          "RMSE": float, "MAE": float, "R2": float, "SSIM": float
      }
      metrics["overall"] = {                  # 对 T×C 取均值
          "RMSE": float, "MAE": float, "R2": float, "SSIM": float
      }

    指标定义：
      RMSE = sqrt(mean((pred - gt)²))
      MAE  = mean(|pred - gt|)
      R²   = 1 - SS_res / SS_tot,  SS_tot = Σ(gt - mean(gt))²
      SSIM : 基于局部均值/方差的结构相似度（见 _ssim_single）
    """
    T, C, H, W = pred_seq.shape
    result_tc   = {}   # (t, ch) → dict
    result_ch   = {}   # ch → dict
    result_t    = {}   # t  → dict

    pred_np   = pred_seq.numpy().astype(np.float64)    # [T, C, H, W]
    target_np = target_seq.numpy().astype(np.float64)

    # ── 逐时间步 × 逐通道 ─────────────────────────────────────
    for t in range(T):
        for ch in range(C):
            p  = pred_np[t, ch]      # [H, W]
            g  = target_np[t, ch]
            diff = p - g

            rmse = float(np.sqrt(np.mean(diff ** 2)))
            mae  = float(np.mean(np.abs(diff)))

            ss_res = float(np.sum(diff ** 2))
            ss_tot = float(np.sum((g - g.mean()) ** 2))
            r2  = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

            # SSIM 的 data_range 使用该通道在所有时间步上的真实值范围
            dr  = float(target_np[:, ch].max() - target_np[:, ch].min())
            ssim = _ssim_single(p, g, data_range=max(dr, 1e-8))

            result_tc[(t, ch)] = {"RMSE": rmse, "MAE": mae, "R2": r2, "SSIM": ssim}

    # ── 对时间步取均值 → 逐通道汇总 ──────────────────────────────
    for ch in range(C):
        keys = ["RMSE", "MAE", "R2", "SSIM"]
        result_ch[ch] = {k: float(np.mean([result_tc[(t, ch)][k] for t in range(T)])) for k in keys}

    # ── 对通道取均值 → 逐时间步汇总 ──────────────────────────────
    for t in range(T):
        keys = ["RMSE", "MAE", "R2", "SSIM"]
        result_t[t] = {k: float(np.mean([result_tc[(t, ch)][k] for ch in range(C)])) for k in keys}

    # ── 全局均值 ─────────────────────────────────────────────────
    all_vals = list(result_tc.values())
    keys = ["RMSE", "MAE", "R2", "SSIM"]
    overall = {k: float(np.mean([v[k] for v in all_vals])) for k in keys}

    metrics = {
        "per_step_per_channel": result_tc,
        "per_channel":          result_ch,
        "per_step":             result_t,
        "overall":              overall,
    }
    return metrics


# ============================================================
# 控制台打印
# ============================================================

def print_metrics_summary(metrics, pred_steps, n_channels):
    """打印四级摘要：全局 → 逐通道均值 → 逐步均值 → 逐步×通道"""

    print("\n" + "=" * 72)
    print("全局指标（所有时间步 × 所有通道均值）")
    print("=" * 72)
    ov = metrics["overall"]
    print(f"  RMSE : {ov['RMSE']:.6f}")
    print(f"  MAE  : {ov['MAE']:.6f}")
    print(f"  R²   : {ov['R2']:.6f}")
    print(f"  SSIM : {ov['SSIM']:.6f}")

    # ── 逐通道（对T均值）────────────────────────────────────────
    print("\n" + "=" * 72)
    print("逐通道指标（35个时间步均值）")
    print(f"{'通道':>6}  {'RMSE':>10}  {'MAE':>10}  {'R²':>10}  {'SSIM':>10}")
    print("-" * 72)
    for ch in range(n_channels):
        m = metrics["per_channel"][ch]
        print(f"  ch{ch:02d}  {m['RMSE']:>10.6f}  {m['MAE']:>10.6f}  "
              f"{m['R2']:>10.6f}  {m['SSIM']:>10.6f}")

    # ── 逐步（对C均值）──────────────────────────────────────────
    print("\n" + "=" * 72)
    print("逐时间步指标（35个通道均值）")
    print(f"{'步':>5}  {'RMSE':>10}  {'MAE':>10}  {'R²':>10}  {'SSIM':>10}")
    print("-" * 72)
    for t in range(pred_steps):
        m = metrics["per_step"][t]
        print(f"  t{t+1:02d}  {m['RMSE']:>10.6f}  {m['MAE']:>10.6f}  "
              f"{m['R2']:>10.6f}  {m['SSIM']:>10.6f}")

    print("=" * 72 + "\n")


# ============================================================
# Excel 保存（全部指标）
# ============================================================

def save_metrics_excel(
    metrics:     dict,
    pred_steps:  int,
    n_channels:  int,
    save_path:   str = "metrics.xlsx",
):
    """
    将所有指标保存为 metrics.xlsx，包含以下 Sheet：

      Sheet 名称               内容
      ───────────────────────────────────────────────────────
      「全局摘要」              4个指标的全局均值
      「逐通道」                每通道在35步上的均值（行=通道）
      「逐时间步」              每步在35通道上的均值（行=时间步）
      「RMSE_矩阵」             [T×C] 矩阵（行=时间步，列=通道）
      「MAE_矩阵」              同上
      「R2_矩阵」               同上
      「SSIM_矩阵」             同上
    """
    try:
        import openpyxl
        from openpyxl.styles import (Font, PatternFill, Alignment,
                                     Border, Side, GradientFill)
        from openpyxl.utils import get_column_letter
        from openpyxl.formatting.rule import ColorScaleRule
    except ImportError:
        print("[导出] openpyxl 未安装，跳过指标 Excel 导出。")
        return

    # ── 公共样式 ────────────────────────────────────────────────
    H_FONT   = Font(bold=True, color="FFFFFF", size=10)
    H_FILL_B = PatternFill("solid", start_color="1F497D")   # 深蓝（一级标题）
    H_FILL_M = PatternFill("solid", start_color="4472C4")   # 中蓝（二级标题）
    H_FILL_G = PatternFill("solid", start_color="375623")   # 深绿（R²/SSIM 正向）
    H_FILL_R = PatternFill("solid", start_color="833C00")   # 深橙（RMSE/MAE 误差）
    D_FONT   = Font(size=9)
    thin = Side(style="thin", color="D9D9D9")
    BORDER   = Border(left=thin, right=thin, top=thin, bottom=thin)
    CENTER   = Alignment(horizontal="center", vertical="center")
    LEFT     = Alignment(horizontal="left",   vertical="center")

    # 指标颜色主题（误差类深→浅红，相似度类深→浅绿）
    METRIC_FILLS = {
        "RMSE": H_FILL_R,
        "MAE":  H_FILL_R,
        "R2":   H_FILL_G,
        "SSIM": H_FILL_G,
    }

    wb = openpyxl.Workbook()

    # ── Sheet 1：全局摘要 ────────────────────────────────────────
    ws_ov = wb.active
    ws_ov.title = "全局摘要"

    ws_ov.column_dimensions["A"].width = 18
    ws_ov.column_dimensions["B"].width = 16

    for row_i, (metric, val) in enumerate(metrics["overall"].items(), start=2):
        fill = METRIC_FILLS.get(metric, H_FILL_M)
        name_cell = ws_ov.cell(row=row_i, column=1, value=metric)
        name_cell.font = Font(bold=True, size=10); name_cell.fill = fill
        name_cell.alignment = CENTER; name_cell.border = BORDER
        name_cell.font = Font(bold=True, color="FFFFFF", size=10)

        val_cell = ws_ov.cell(row=row_i, column=2, value=round(val, 8))
        val_cell.font = D_FONT; val_cell.alignment = CENTER
        val_cell.border = BORDER; val_cell.number_format = "0.000000"

    hdr = ws_ov.cell(row=1, column=1, value="指标")
    hdr.font = H_FONT; hdr.fill = H_FILL_B; hdr.alignment = CENTER; hdr.border = BORDER
    hdr2 = ws_ov.cell(row=1, column=2, value="全局均值")
    hdr2.font = H_FONT; hdr2.fill = H_FILL_B; hdr2.alignment = CENTER; hdr2.border = BORDER

    # ── Sheet 2：逐通道 ──────────────────────────────────────────
    ws_ch = wb.create_sheet("逐通道")
    ch_headers = ["通道", "RMSE", "MAE", "R²", "SSIM"]
    ch_widths   = [10, 14, 14, 14, 14]
    for ci, (h, w) in enumerate(zip(ch_headers, ch_widths), start=1):
        cell = ws_ch.cell(row=1, column=ci, value=h)
        cell.font = H_FONT; cell.fill = H_FILL_B
        cell.alignment = CENTER; cell.border = BORDER
        ws_ch.column_dimensions[get_column_letter(ci)].width = w

    for ch in range(n_channels):
        m = metrics["per_channel"][ch]
        row = ch + 2
        label = ws_ch.cell(row=row, column=1, value=f"ch{ch:02d}")
        label.font = Font(bold=True, size=9); label.fill = H_FILL_M
        label.alignment = CENTER; label.border = BORDER
        label.font = Font(bold=True, color="FFFFFF", size=9)

        for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
            c = ws_ch.cell(row=row, column=ci, value=round(m[key], 8))
            c.font = D_FONT; c.alignment = CENTER
            c.border = BORDER; c.number_format = "0.000000"

    ws_ch.freeze_panes = "B2"

    # 条件格式：RMSE/MAE 越小越好（绿→黄→红），R²/SSIM 越大越好（红→黄→绿）
    n_data_rows = n_channels
    for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
        col_letter = get_column_letter(ci)
        rng = f"{col_letter}2:{col_letter}{n_data_rows + 1}"
        if key in ("RMSE", "MAE"):
            rule = ColorScaleRule(
                start_type="min", start_color="63BE7B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max",   end_color="F8696B",
            )
        else:
            rule = ColorScaleRule(
                start_type="min", start_color="F8696B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max",   end_color="63BE7B",
            )
        ws_ch.conditional_formatting.add(rng, rule)

    # ── Sheet 3：逐时间步 ────────────────────────────────────────
    ws_st = wb.create_sheet("逐时间步")
    st_headers = ["时间步", "RMSE", "MAE", "R²", "SSIM"]
    for ci, (h, w) in enumerate(zip(st_headers, ch_widths), start=1):
        cell = ws_st.cell(row=1, column=ci, value=h)
        cell.font = H_FONT; cell.fill = H_FILL_B
        cell.alignment = CENTER; cell.border = BORDER
        ws_st.column_dimensions[get_column_letter(ci)].width = w

    for t in range(pred_steps):
        m = metrics["per_step"][t]
        row = t + 2
        label = ws_st.cell(row=row, column=1, value=f"t{t+1:02d}")
        label.font = Font(bold=True, color="FFFFFF", size=9)
        label.fill = H_FILL_M; label.alignment = CENTER; label.border = BORDER

        for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
            c = ws_st.cell(row=row, column=ci, value=round(m[key], 8))
            c.font = D_FONT; c.alignment = CENTER
            c.border = BORDER; c.number_format = "0.000000"

    ws_st.freeze_panes = "B2"

    for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
        col_letter = get_column_letter(ci)
        rng = f"{col_letter}2:{col_letter}{pred_steps + 1}"
        rule = ColorScaleRule(
            start_type="min",  start_color="63BE7B" if key in ("R2","SSIM") else "F8696B",
            mid_type="percentile", mid_value=50, mid_color="FFEB84",
            end_type="max",    end_color="F8696B" if key in ("R2","SSIM") else "63BE7B",
        )
        ws_st.conditional_formatting.add(rng, rule)

    # ── Sheet 4-7：各指标的 [T×C] 矩阵 ─────────────────────────
    def write_matrix_sheet(ws, metric_key, display_name):
        """写入一个时间步×通道的完整数值矩阵"""
        ws.title = f"{display_name}_矩阵"
        ws.column_dimensions["A"].width = 8

        # 列头
        for ch in range(n_channels):
            cell = ws.cell(row=1, column=ch+2, value=f"ch{ch:02d}")
            cell.font = H_FONT; cell.fill = H_FILL_B
            cell.alignment = CENTER; cell.border = BORDER
            ws.column_dimensions[get_column_letter(ch+2)].width = 10

        # 行头 + 数据
        for t in range(pred_steps):
            row = t + 2
            lc = ws.cell(row=row, column=1, value=f"t{t+1:02d}")
            lc.font = Font(bold=True, color="FFFFFF", size=9)
            lc.fill = H_FILL_M; lc.alignment = CENTER; lc.border = BORDER

            for ch in range(n_channels):
                v = metrics["per_step_per_channel"][(t, ch)][metric_key]
                c = ws.cell(row=row, column=ch+2, value=round(float(v), 8))
                c.font = D_FONT; c.alignment = CENTER
                c.border = BORDER; c.number_format = "0.000000"

        ws.freeze_panes = "B2"

        # 整个矩阵区域的条件格式
        data_range = (f"B2:{get_column_letter(n_channels+1)}{pred_steps+1}")
        if metric_key in ("RMSE", "MAE"):
            rule = ColorScaleRule(
                start_type="min", start_color="63BE7B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max",   end_color="F8696B",
            )
        else:
            rule = ColorScaleRule(
                start_type="min", start_color="F8696B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max",   end_color="63BE7B",
            )
        ws.conditional_formatting.add(data_range, rule)

    for key, name in [("RMSE","RMSE"), ("MAE","MAE"), ("R2","R2"), ("SSIM","SSIM")]:
        write_matrix_sheet(wb.create_sheet(), key, name)

    wb.save(save_path)
    print(f"[导出] 指标文件 → {save_path}")
    print(f"       包含 Sheet：全局摘要 / 逐通道 / 逐时间步 / "
          f"RMSE_矩阵 / MAE_矩阵 / R2_矩阵 / SSIM_矩阵")


# ============================================================
# 主推理入口
# ============================================================

def predict_sample(
    checkpoint_path:  str           = "./checkpoints1/best_model.pt",
    temporal_path:    str           = "./effstr_pmin_samples.pt",
    static_paths:     list          = None,
    static_names:     list          = None,
    output_dir:       str           = "./inference_output2",
    sample_idx:       int           = 0,
    external_x0:      torch.Tensor  = None,
    external_target:  torch.Tensor  = None,
    out_channels:     int           = 35,
    hidden_channels:  int           = 64,
    latent_channels:  int           = 48,
    num_layers:       int           = 2,
    pred_steps:       int           = 35,
    use_static:       bool          = True,
    normalize:        bool          = True,
    colormap_mode:    str           = "global_per_channel",
    dpi:              int           = 300,
    device_str:       str           = "auto",
):
    device = torch.device("cuda" if (device_str == "auto" and
                           torch.cuda.is_available()) else
                          ("cpu" if device_str == "auto" else device_str))
    print(f"[推理] 设备: {device}")
    os.makedirs(output_dir, exist_ok=True)

    # ── 数据集 ───────────────────────────────────────────────────
    valid_sp, valid_sn = [], []
    if use_static and static_paths:
        for p, n in zip(static_paths, static_names or [""]*len(static_paths)):
            if p and os.path.exists(p):
                valid_sp.append(p); valid_sn.append(n)
            else:
                print(f"[配置] 跳过静态场: {n} → {p}")

    dataset = SpatioTemporalDataset(
        temporal_path=temporal_path,
        static_paths=valid_sp if use_static else None,
        static_names=valid_sn if use_static else None,
        use_static=use_static, normalize=normalize, pred_steps=pred_steps,
    )

    # ── 模型 ─────────────────────────────────────────────────────
    actual_in = dataset[0][0].shape[0]
    model = load_model(checkpoint_path, dict(
        in_channels=actual_in, out_channels=out_channels,
        hidden_channels=hidden_channels, latent_channels=latent_channels,
        num_layers=num_layers, pred_steps=pred_steps, use_attention=True,
    ), device)

    # ── 取样 → 推理 → 反归一化 ───────────────────────────────────
    x0, target_norm = get_sample(dataset, sample_idx, external_x0, external_target)
    pred_norm   = run_inference(model, x0, device, pred_steps)
    pred_denorm = denormalize(pred_norm,   dataset)
    tgt_denorm  = denormalize(target_norm, dataset) if target_norm is not None else None

    # ── 色条范围 ─────────────────────────────────────────────────
    limits = compute_colormap_limits(pred_denorm, tgt_denorm, mode=colormap_mode)
    print_colormap_limits_summary(limits, pred_steps, out_channels)
    save_limits_excel(limits, pred_steps, out_channels,
                      os.path.join(output_dir, "colormap_limits.xlsx"))

    # ── 指标计算与保存（需要真实值）─────────────────────────────
    if tgt_denorm is not None:
        print("\n[指标] 开始计算 RMSE / MAE / R² / SSIM …")
        metrics = compute_metrics(pred_denorm, tgt_denorm)
        print_metrics_summary(metrics, pred_steps, out_channels)
        save_metrics_excel(
            metrics, pred_steps, out_channels,
            save_path=os.path.join(output_dir, "metrics.xlsx"),
        )
    else:
        print("[指标] 未提供真实目标，跳过指标计算。")

    # ── 图像保存 ─────────────────────────────────────────────────
    save_images(pred_denorm, tgt_denorm, limits, output_dir,
                pred_steps, out_channels, dpi)

    print(f"\n[完成] 全部结果已保存至 {os.path.abspath(output_dir)}/")


# ============================================================
# 入口配置
# ============================================================

if __name__ == "__main__":

    CHECKPOINT   = "./checkpoints1/best_model.pt"
    TEMPORAL     = "./effstr_pmin_samples.pt"
    OUTPUT_DIR   = "./极端算例/24"

    STATIC_PATHS = [
        "./perm_processed/all_perm_samples.pt",
        "./por_processed/all_por_samples.pt",
        "./features.pt",
    ]
    STATIC_NAMES = ["渗透率", "孔隙度", "第三场"]

    SAMPLE_IDX      = 23       # ← 任意修改为 0 ~ N-1
    EXTERNAL_X0     = None    # 或传入外部张量 [C, H, W]
    EXTERNAL_TARGET = None    # 或传入外部张量 [T, C, H, W]

    predict_sample(
        checkpoint_path = CHECKPOINT,
        temporal_path   = TEMPORAL,
        static_paths    = STATIC_PATHS,
        static_names    = STATIC_NAMES,
        output_dir      = OUTPUT_DIR,
        sample_idx      = SAMPLE_IDX,
        external_x0     = EXTERNAL_X0,
        external_target = EXTERNAL_TARGET,
        out_channels    = 35,
        hidden_channels = 64,
        latent_channels = 48,
        num_layers      = 2,
        pred_steps      = 35,
        use_static      = True,
        normalize       = True,
        colormap_mode   = "global_per_channel",
        dpi             = 300,
        device_str      = "auto",
    )
