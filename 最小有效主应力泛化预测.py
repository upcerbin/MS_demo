"""
批量样本评估脚本（随机抽取 100/300 样本）
==========================================
功能：
  - 从 300 个样本中随机（可复现）抽取 100 个
  - 逐样本推理 → 反归一化 → 计算 RMSE / MAE / R² / SSIM
  - 汇总为以下维度的统计量（均值 ± 标准差）：
      · 全局（100 样本 × 35 步 × 35 通道）
      · 逐通道（对 100 样本 × 35 步 取均值）
      · 逐时间步（对 100 样本 × 35 通道 取均值）
      · 逐样本（对 35 步 × 35 通道 取均值）
  - 所有指标保存为 batch_metrics.xlsx（多 Sheet）
  - 不生成任何预测图像

作者：Claude | 日期：2026-05-13
"""

import os
import random
import torch
import numpy as np
from pathlib import Path

from model_train_stress import (
    SpatioTemporalPredictor,
    SpatioTemporalDataset,
)


# ============================================================
# 复用工具函数
# ============================================================

def load_model(checkpoint_path, model_kwargs, device):
    model = SpatioTemporalPredictor(**model_kwargs).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    key   = "model_state" if "model_state" in ckpt else "state_dict"
    model.load_state_dict(ckpt[key])
    model.eval()
    print(f"[加载] epoch={ckpt.get('epoch','?')}, "
          f"val_loss={ckpt.get('val_loss', float('nan')):.6f}")
    print(f"[加载] 参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model


def run_inference(model, x0, device, pred_steps):
    with torch.no_grad():
        pred = model.predict(x0.unsqueeze(0).to(device), steps=pred_steps)
    return pred.cpu().squeeze(0)   # [T, C, H, W]


def denormalize(tensor, dataset):
    if not dataset.normalize:
        return tensor
    mean = dataset.temporal_mean.squeeze(1).cpu()
    std  = dataset.temporal_std.squeeze(1).cpu()
    if tensor.dim() == 3:
        return tensor * std.squeeze(0) + mean.squeeze(0)
    return tensor * std + mean


# ============================================================
# SSIM（纯 NumPy，与单样本脚本保持一致）
# ============================================================

def _ssim_single(pred_map: np.ndarray, gt_map: np.ndarray,
                 data_range: float = None) -> float:
    from scipy.ndimage import uniform_filter
    if data_range is None:
        data_range = float(
            max(pred_map.max(), gt_map.max()) -
            min(pred_map.min(), gt_map.min())
        )
    if data_range < 1e-10:
        return 1.0
    K1, K2, WIN = 0.01, 0.03, 7
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    p, g = pred_map.astype(np.float64), gt_map.astype(np.float64)
    mu_x  = uniform_filter(p,     size=WIN)
    mu_y  = uniform_filter(g,     size=WIN)
    sig_x = uniform_filter(p*p,   size=WIN) - mu_x**2
    sig_y = uniform_filter(g*g,   size=WIN) - mu_y**2
    sig_xy= uniform_filter(p*g,   size=WIN) - mu_x*mu_y
    num   = (2*mu_x*mu_y + C1) * (2*sig_xy + C2)
    den   = (mu_x**2 + mu_y**2 + C1) * (sig_x + sig_y + C2)
    return float((num / (den + 1e-12)).mean())


# ============================================================
# 单样本指标计算（返回 [T, C] 的各指标矩阵）
# ============================================================

def compute_sample_metrics(
    pred_seq:   torch.Tensor,   # [T, C, H, W]
    target_seq: torch.Tensor,   # [T, C, H, W]
) -> dict:
    """
    返回 shape 均为 [T, C] 的 numpy 数组：
      {"RMSE": ..., "MAE": ..., "R2": ..., "SSIM": ...}
    """
    T, C, H, W = pred_seq.shape
    pred_np   = pred_seq.numpy().astype(np.float64)
    target_np = target_seq.numpy().astype(np.float64)

    rmse_mat = np.zeros((T, C))
    mae_mat  = np.zeros((T, C))
    r2_mat   = np.zeros((T, C))
    ssim_mat = np.zeros((T, C))

    # 每通道的真实值动态范围（用于 SSIM）
    ch_dr = np.array([
        float(target_np[:, ch].max() - target_np[:, ch].min())
        for ch in range(C)
    ])

    for t in range(T):
        for ch in range(C):
            p   = pred_np[t, ch]
            g   = target_np[t, ch]
            diff = p - g

            rmse_mat[t, ch] = np.sqrt(np.mean(diff**2))
            mae_mat[t, ch]  = np.mean(np.abs(diff))

            ss_res = np.sum(diff**2)
            ss_tot = np.sum((g - g.mean())**2)
            r2_mat[t, ch]   = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

            ssim_mat[t, ch] = _ssim_single(p, g, data_range=max(ch_dr[ch], 1e-8))

    return {"RMSE": rmse_mat, "MAE": mae_mat, "R2": r2_mat, "SSIM": ssim_mat}


# ============================================================
# 汇总 100 个样本的指标
# ============================================================

def aggregate_metrics(
    all_sample_metrics: list,   # list of dict，每元素形如 {"RMSE": [T,C], ...}
    pred_steps: int,
    n_channels: int,
    sample_ids: list,
) -> dict:
    """
    输入：100 个样本各自的 [T, C] 指标矩阵
    输出：
      "per_channel"  : {ch: {"RMSE": mean, "MAE": mean, "R2": mean, "SSIM": mean,
                              "RMSE_std": std, ...}}
      "per_step"     : {t:  {...}}
      "per_sample"   : {i:  {...}}   （i 为列表下标，sample_id 另存）
      "overall"      : {"RMSE": mean, ..., "RMSE_std": std, ...}
      "sample_ids"   : list of int
    """
    keys = ["RMSE", "MAE", "R2", "SSIM"]
    N    = len(all_sample_metrics)

    # ── 堆叠为 [N, T, C] ──────────────────────────────────────
    stacked = {k: np.stack([m[k] for m in all_sample_metrics], axis=0)
               for k in keys}   # each [N, T, C]

    # ── 逐通道（对 N×T 轴均值/标准差）────────────────────────
    per_channel = {}
    for ch in range(n_channels):
        per_channel[ch] = {}
        for k in keys:
            vals = stacked[k][:, :, ch].ravel()   # N*T 个值
            per_channel[ch][k]          = float(vals.mean())
            per_channel[ch][f"{k}_std"] = float(vals.std())

    # ── 逐时间步（对 N×C 轴）─────────────────────────────────
    per_step = {}
    for t in range(pred_steps):
        per_step[t] = {}
        for k in keys:
            vals = stacked[k][:, t, :].ravel()   # N*C 个值
            per_step[t][k]          = float(vals.mean())
            per_step[t][f"{k}_std"] = float(vals.std())

    # ── 逐样本（对 T×C 轴）───────────────────────────────────
    per_sample = {}
    for i in range(N):
        per_sample[i] = {}
        for k in keys:
            vals = stacked[k][i].ravel()   # T*C 个值
            per_sample[i][k]          = float(vals.mean())
            per_sample[i][f"{k}_std"] = float(vals.std())

    # ── 全局（对 N×T×C 轴）──────────────────────────────────
    overall = {}
    for k in keys:
        vals = stacked[k].ravel()
        overall[k]          = float(vals.mean())
        overall[f"{k}_std"] = float(vals.std())

    # ── 各指标均值矩阵（对 N 轴均值）→ [T, C] ────────────────
    mean_matrix = {k: stacked[k].mean(axis=0) for k in keys}

    return {
        "per_channel":  per_channel,
        "per_step":     per_step,
        "per_sample":   per_sample,
        "overall":      overall,
        "mean_matrix":  mean_matrix,   # [T, C] 平均误差矩阵
        "sample_ids":   sample_ids,
    }


# ============================================================
# 控制台打印汇总
# ============================================================

def print_aggregate_summary(agg, pred_steps, n_channels):
    ov = agg["overall"]
    print("\n" + "=" * 76)
    print(f"全局指标（{len(agg['sample_ids'])} 样本 × {pred_steps} 步 × {n_channels} 通道均值）")
    print("=" * 76)
    for k in ["RMSE", "MAE", "R2", "SSIM"]:
        print(f"  {k:<6}: {ov[k]:.6f}  ±  {ov[k+'_std']:.6f}")

    print("\n" + "=" * 76)
    print("逐通道指标（100 样本 × 35 步均值）")
    print(f"{'通道':>6}  {'RMSE':>12}  {'MAE':>12}  {'R²':>12}  {'SSIM':>12}")
    print("-" * 76)
    for ch in range(n_channels):
        m = agg["per_channel"][ch]
        print(f"  ch{ch:02d}  {m['RMSE']:>12.6f}  {m['MAE']:>12.6f}  "
              f"{m['R2']:>12.6f}  {m['SSIM']:>12.6f}")

    print("\n" + "=" * 76)
    print("逐时间步指标（100 样本 × 35 通道均值）")
    print(f"{'步':>5}  {'RMSE':>12}  {'MAE':>12}  {'R²':>12}  {'SSIM':>12}")
    print("-" * 76)
    for t in range(pred_steps):
        m = agg["per_step"][t]
        print(f"  t{t+1:02d}  {m['RMSE']:>12.6f}  {m['MAE']:>12.6f}  "
              f"{m['R2']:>12.6f}  {m['SSIM']:>12.6f}")
    print("=" * 76 + "\n")


# ============================================================
# Excel 保存
# ============================================================

def save_aggregate_excel(
    agg:        dict,
    pred_steps: int,
    n_channels: int,
    save_path:  str = "batch_metrics.xlsx",
):
    """
    Sheet 列表：
      全局摘要        — 4 指标的均值 ± 标准差
      逐通道          — 每通道在 100 样本×35 步上的均值 ± 标准差
      逐时间步        — 每步在 100 样本×35 通道上的均值 ± 标准差
      逐样本          — 每样本在 35 步×35 通道上的均值（按样本 ID 排序）
      RMSE_均值矩阵   — [T×C] 在 100 样本上的均值
      MAE_均值矩阵    — 同上
      R2_均值矩阵     — 同上
      SSIM_均值矩阵   — 同上
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        from openpyxl.formatting.rule import ColorScaleRule
    except ImportError:
        print("[导出] openpyxl 未安装，跳过 Excel 导出。")
        return

    # ── 公共样式 ────────────────────────────────────────────────
    H_FONT = Font(bold=True, color="FFFFFF", size=10)
    D_FONT = Font(size=9)
    FILL_B = PatternFill("solid", start_color="1F497D")   # 深蓝
    FILL_M = PatternFill("solid", start_color="4472C4")   # 中蓝
    thin   = Side(style="thin", color="D9D9D9")
    BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
    CENTER = Alignment(horizontal="center", vertical="center")
    FMT6   = "0.000000"

    FILL_ERR = PatternFill("solid", start_color="833C00")  # 误差类标题（深橙）
    FILL_SIM = PatternFill("solid", start_color="375623")  # 相似度类标题（深绿）
    METRIC_FILLS = {"RMSE": FILL_ERR, "MAE": FILL_ERR, "R2": FILL_SIM, "SSIM": FILL_SIM}

    def hdr(ws, row, col, val, fill=None):
        c = ws.cell(row=row, column=col, value=val)
        c.font = H_FONT
        c.fill = fill or FILL_B
        c.alignment = CENTER
        c.border = BORDER
        return c

    def dat(ws, row, col, val):
        c = ws.cell(row=row, column=col, value=round(float(val), 8))
        c.font = D_FONT; c.alignment = CENTER
        c.border = BORDER; c.number_format = FMT6
        return c

    def cond_fmt(ws, col_letter, row_start, row_end, key):
        rng = f"{col_letter}{row_start}:{col_letter}{row_end}"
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
        ws.conditional_formatting.add(rng, rule)

    wb = openpyxl.Workbook()

    # ── Sheet 1：全局摘要 ────────────────────────────────────────
    ws = wb.active
    ws.title = "全局摘要"
    ws.column_dimensions["A"].width = 10
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 14

    hdr(ws, 1, 1, "指标")
    hdr(ws, 1, 2, "均值")
    hdr(ws, 1, 3, "标准差")

    ov = agg["overall"]
    for ri, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
        c = ws.cell(row=ri, column=1, value=key)
        c.font = Font(bold=True, color="FFFFFF", size=10)
        c.fill = METRIC_FILLS[key]; c.alignment = CENTER; c.border = BORDER
        dat(ws, ri, 2, ov[key])
        dat(ws, ri, 3, ov[f"{key}_std"])

    # ── Sheet 2：逐通道 ──────────────────────────────────────────
    ws2 = wb.create_sheet("逐通道")
    cols = ["通道", "RMSE均值", "RMSE标准差", "MAE均值", "MAE标准差",
            "R²均值",  "R²标准差",  "SSIM均值", "SSIM标准差"]
    widths = [10, 12, 12, 12, 12, 12, 12, 12, 12]
    for ci, (h, w) in enumerate(zip(cols, widths), 1):
        hdr(ws2, 1, ci, h)
        ws2.column_dimensions[get_column_letter(ci)].width = w

    for ch in range(n_channels):
        m   = agg["per_channel"][ch]
        row = ch + 2
        c = ws2.cell(row=row, column=1, value=f"ch{ch:02d}")
        c.font = Font(bold=True, color="FFFFFF", size=9)
        c.fill = FILL_M; c.alignment = CENTER; c.border = BORDER
        ci = 2
        for key in ["RMSE", "MAE", "R2", "SSIM"]:
            dat(ws2, row, ci,   m[key])
            dat(ws2, row, ci+1, m[f"{key}_std"])
            ci += 2

    ws2.freeze_panes = "B2"
    # 条件格式（均值列）
    for ci_idx, key in zip([2, 4, 6, 8], ["RMSE", "MAE", "R2", "SSIM"]):
        cond_fmt(ws2, get_column_letter(ci_idx), 2, n_channels+1, key)

    # ── Sheet 3：逐时间步 ────────────────────────────────────────
    ws3 = wb.create_sheet("逐时间步")
    cols3 = ["时间步", "RMSE均值", "RMSE标准差", "MAE均值", "MAE标准差",
             "R²均值",  "R²标准差",  "SSIM均值", "SSIM标准差"]
    for ci, (h, w) in enumerate(zip(cols3, widths), 1):
        hdr(ws3, 1, ci, h)
        ws3.column_dimensions[get_column_letter(ci)].width = w

    for t in range(pred_steps):
        m   = agg["per_step"][t]
        row = t + 2
        c = ws3.cell(row=row, column=1, value=f"t{t+1:02d}")
        c.font = Font(bold=True, color="FFFFFF", size=9)
        c.fill = FILL_M; c.alignment = CENTER; c.border = BORDER
        ci = 2
        for key in ["RMSE", "MAE", "R2", "SSIM"]:
            dat(ws3, row, ci,   m[key])
            dat(ws3, row, ci+1, m[f"{key}_std"])
            ci += 2

    ws3.freeze_panes = "B2"
    for ci_idx, key in zip([2, 4, 6, 8], ["RMSE", "MAE", "R2", "SSIM"]):
        cond_fmt(ws3, get_column_letter(ci_idx), 2, pred_steps+1, key)

    # ── Sheet 4：逐样本 ──────────────────────────────────────────
    ws4 = wb.create_sheet("逐样本")
    cols4 = ["样本ID", "RMSE", "MAE", "R²", "SSIM"]
    for ci, (h, w) in enumerate(zip(cols4, [10, 14, 14, 14, 14]), 1):
        hdr(ws4, 1, ci, h)
        ws4.column_dimensions[get_column_letter(ci)].width = w

    N = len(agg["sample_ids"])
    # 按样本 ID 排序显示
    sorted_items = sorted(
        [(agg["sample_ids"][i], agg["per_sample"][i]) for i in range(N)],
        key=lambda x: x[0]
    )
    for row_i, (sid, m) in enumerate(sorted_items, start=2):
        c = ws4.cell(row=row_i, column=1, value=sid)
        c.font = Font(bold=True, color="FFFFFF", size=9)
        c.fill = FILL_M; c.alignment = CENTER; c.border = BORDER
        for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
            dat(ws4, row_i, ci, m[key])

    ws4.freeze_panes = "B2"
    for ci_idx, key in zip([2, 3, 4, 5], ["RMSE", "MAE", "R2", "SSIM"]):
        cond_fmt(ws4, get_column_letter(ci_idx), 2, N+1, key)

    # ── Sheet 5-8：各指标均值矩阵 [T × C] ────────────────────────
    def write_matrix_sheet(ws_new, metric_key, display_name):
        ws_new.title = f"{display_name}_均值矩阵"
        ws_new.column_dimensions["A"].width = 8
        for ch in range(n_channels):
            hdr(ws_new, 1, ch+2, f"ch{ch:02d}")
            ws_new.column_dimensions[get_column_letter(ch+2)].width = 10
        mat = agg["mean_matrix"][metric_key]   # [T, C]
        for t in range(pred_steps):
            row = t + 2
            c = ws_new.cell(row=row, column=1, value=f"t{t+1:02d}")
            c.font = Font(bold=True, color="FFFFFF", size=9)
            c.fill = FILL_M; c.alignment = CENTER; c.border = BORDER
            for ch in range(n_channels):
                dat(ws_new, row, ch+2, float(mat[t, ch]))
        ws_new.freeze_panes = "B2"
        # 整矩阵条件格式
        rng = f"B2:{get_column_letter(n_channels+1)}{pred_steps+1}"
        ws_new.conditional_formatting.add(
            rng,
            ColorScaleRule(
                start_type="min",
                start_color="63BE7B" if metric_key in ("R2","SSIM") else "F8696B",
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max",
                end_color="F8696B" if metric_key in ("R2","SSIM") else "63BE7B",
            )
        )

    for k, name in [("RMSE","RMSE"), ("MAE","MAE"), ("R2","R2"), ("SSIM","SSIM")]:
        write_matrix_sheet(wb.create_sheet(), k, name)

    wb.save(save_path)
    print(f"[导出] 批量指标 → {save_path}")
    sheets = ["全局摘要", "逐通道", "逐时间步", "逐样本",
              "RMSE_均值矩阵", "MAE_均值矩阵", "R2_均值矩阵", "SSIM_均值矩阵"]
    print(f"       包含 Sheet：{' / '.join(sheets)}")


# ============================================================
# 主批量评估入口
# ============================================================

def batch_evaluate(
    checkpoint_path:  str  = "./checkpoints1/best_model.pt",
    temporal_path:    str  = "./effstr_pmin_samples.pt",
    static_paths:     list = None,
    static_names:     list = None,
    output_dir:       str  = "./batch_eval_output",
    n_total:          int  = 300,
    n_sample:         int  = 100,
    random_seed:      int  = 42,
    out_channels:     int  = 35,
    hidden_channels:  int  = 64,
    latent_channels:  int  = 48,
    num_layers:       int  = 2,
    pred_steps:       int  = 35,
    use_static:       bool = True,
    normalize:        bool = True,
    device_str:       str  = "auto",
):
    # ── 基础设置 ─────────────────────────────────────────────────
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available())
        else ("cpu" if device_str == "auto" else device_str)
    )
    print(f"[批量评估] 设备: {device}")
    os.makedirs(output_dir, exist_ok=True)

    # ── 随机抽取样本索引（固定种子保证可复现）────────────────────
    rng = random.Random(random_seed)
    sample_ids = sorted(rng.sample(range(n_total), n_sample))
    print(f"[抽样] seed={random_seed}，从 {n_total} 个样本中抽取 {n_sample} 个")
    print(f"       索引范围: [{sample_ids[0]}, {sample_ids[-1]}]")

    # 保存抽样索引到文本文件
    idx_path = os.path.join(output_dir, "sampled_indices.txt")
    with open(idx_path, "w") as f:
        f.write(f"# seed={random_seed}, n_total={n_total}, n_sample={n_sample}\n")
        f.write(", ".join(map(str, sample_ids)) + "\n")
    print(f"[抽样] 索引已保存 → {idx_path}")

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

    # ── 逐样本推理与指标计算 ──────────────────────────────────────
    all_metrics = []
    for loop_i, sid in enumerate(sample_ids):
        x0, target_norm = dataset[sid]
        if target_norm is None:
            print(f"[警告] 样本 {sid} 无真实目标，跳过。")
            continue

        pred_norm   = run_inference(model, x0, device, pred_steps)
        pred_denorm = denormalize(pred_norm,   dataset)
        tgt_denorm  = denormalize(target_norm, dataset)

        m = compute_sample_metrics(pred_denorm, tgt_denorm)
        all_metrics.append(m)

        # 进度打印（每 10 个）
        if (loop_i + 1) % 10 == 0 or loop_i == 0:
            cur_rmse = float(m["RMSE"].mean())
            cur_r2   = float(m["R2"].mean())
            print(f"  [{loop_i+1:>3}/{n_sample}] 样本#{sid:<4d}  "
                  f"RMSE={cur_rmse:.5f}  R²={cur_r2:.5f}")

    n_valid = len(all_metrics)
    print(f"\n[推理完成] 有效样本数: {n_valid}/{n_sample}")

    # ── 汇总 ─────────────────────────────────────────────────────
    valid_ids = sample_ids[:n_valid]   # 若有样本被跳过则截断
    agg = aggregate_metrics(all_metrics, pred_steps, out_channels, valid_ids)
    print_aggregate_summary(agg, pred_steps, out_channels)

    # ── 保存 Excel ───────────────────────────────────────────────
    excel_path = os.path.join(output_dir, "batch_metrics.xlsx")
    save_aggregate_excel(agg, pred_steps, out_channels, excel_path)

    print(f"\n[完成] 全部结果已保存至 {os.path.abspath(output_dir)}/")
    return agg


# ============================================================
# 入口配置
# ============================================================

if __name__ == "__main__":

    CHECKPOINT   = "./checkpoints1/best_model.pt"
    TEMPORAL     = "./effstr_pmin_samples.pt"
    OUTPUT_DIR   = "./batch_eval_output"

    STATIC_PATHS = [
        "./perm_processed/all_perm_samples.pt",
        "./por_processed/all_por_samples.pt",
        "./features.pt",
    ]
    STATIC_NAMES = ["渗透率", "孔隙度", "第三场"]

    batch_evaluate(
        checkpoint_path = CHECKPOINT,
        temporal_path   = TEMPORAL,
        static_paths    = STATIC_PATHS,
        static_names    = STATIC_NAMES,
        output_dir      = OUTPUT_DIR,
        n_total         = 100,      # 数据集总样本数
        n_sample        = 100,      # 随机抽取数量
        random_seed     = 42,       # 种子（改变此值可得到不同抽样）
        out_channels    = 35,
        hidden_channels = 64,
        latent_channels = 48,
        num_layers      = 2,
        pred_steps      = 35,
        use_static      = True,
        normalize       = True,
        device_str      = "auto",
    )

