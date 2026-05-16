"""
批量评估脚本（训练集 / 测试集分开统计）
========================================
规则：
  - 前 80 个样本 → 训练集
  - 后 20 个样本 → 测试集
  - 每个样本逐通道 × 逐时间步计算 RMSE / MAE / R² / SSIM
  - 对集合内所有样本取均值，得到该集合的汇总指标
  - 结果保存为 metrics_train.xlsx / metrics_test.xlsx

作者：Claude | 日期：2026-04-02
"""

import os
import torch
import numpy as np
from pathlib import Path

from model_train_stress import (
    SpatioTemporalPredictor,
    SpatioTemporalDataset,
)


# ============================================================
# 工具函数（与原版保持一致）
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


def run_inference(model, x0, device, pred_steps=35):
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
# SSIM（纯 NumPy，与原版相同）
# ============================================================

def _ssim_single(pred_map: np.ndarray, gt_map: np.ndarray,
                 data_range: float = None) -> float:
    from scipy.ndimage import uniform_filter
    if data_range is None:
        data_range = float(
            np.max([pred_map.max(), gt_map.max()]) -
            np.min([pred_map.min(), gt_map.min()])
        )
    if data_range < 1e-10:
        return 1.0
    K1, K2  = 0.01, 0.03
    C1      = (K1 * data_range) ** 2
    C2      = (K2 * data_range) ** 2
    win     = 7
    mu_x    = uniform_filter(pred_map.astype(np.float64), size=win)
    mu_y    = uniform_filter(gt_map.astype(np.float64),   size=win)
    mu_xx   = uniform_filter(pred_map ** 2, size=win)
    mu_yy   = uniform_filter(gt_map  ** 2, size=win)
    mu_xy   = uniform_filter(pred_map * gt_map, size=win)
    sx      = mu_xx - mu_x ** 2
    sy      = mu_yy - mu_y ** 2
    sxy     = mu_xy - mu_x * mu_y
    num     = (2 * mu_x * mu_y + C1) * (2 * sxy + C2)
    den     = (mu_x ** 2 + mu_y ** 2 + C1) * (sx + sy + C2)
    return float((num / (den + 1e-12)).mean())


# ============================================================
# 单样本指标计算（返回 [T, C] 级别的原始数值，便于跨样本累积）
# ============================================================

def compute_metrics_raw(
    pred_seq:   torch.Tensor,   # [T, C, H, W]  反归一化
    target_seq: torch.Tensor,   # [T, C, H, W]  反归一化
) -> dict:
    """
    返回形状均为 [T, C] 的 NumPy 数组，供跨样本平均使用。

      raw["RMSE"][t, ch]
      raw["MAE"][t, ch]
      raw["R2"][t, ch]
      raw["SSIM"][t, ch]
    """
    T, C, H, W = pred_seq.shape
    p_np = pred_seq.numpy().astype(np.float64)
    g_np = target_seq.numpy().astype(np.float64)

    RMSE = np.zeros((T, C))
    MAE  = np.zeros((T, C))
    R2   = np.zeros((T, C))
    SSIM = np.zeros((T, C))

    for ch in range(C):
        dr = float(g_np[:, ch].max() - g_np[:, ch].min())
        dr = max(dr, 1e-8)
        for t in range(T):
            p    = p_np[t, ch]
            g    = g_np[t, ch]
            diff = p - g
            RMSE[t, ch] = np.sqrt(np.mean(diff ** 2))
            MAE[t, ch]  = np.mean(np.abs(diff))
            ss_res = np.sum(diff ** 2)
            ss_tot = np.sum((g - g.mean()) ** 2)
            R2[t, ch]   = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
            SSIM[t, ch] = _ssim_single(p, g, data_range=dr)

    return {"RMSE": RMSE, "MAE": MAE, "R2": R2, "SSIM": SSIM}


# ============================================================
# 从 [T, C] 原始矩阵聚合为四级摘要
# ============================================================

def aggregate_from_raw(raw_tc: dict) -> dict:
    """
    raw_tc：每个键对应形状 [T, C] 的 NumPy 数组（已在样本维度平均）

    返回与原版 compute_metrics 完全相同结构的 dict：
      result["per_step_per_channel"][(t, ch)]
      result["per_channel"][ch]
      result["per_step"][t]
      result["overall"]
    """
    T, C = raw_tc["RMSE"].shape
    keys = ["RMSE", "MAE", "R2", "SSIM"]

    per_tc = {}
    for t in range(T):
        for ch in range(C):
            per_tc[(t, ch)] = {k: float(raw_tc[k][t, ch]) for k in keys}

    per_ch = {ch: {k: float(raw_tc[k][:, ch].mean()) for k in keys}
              for ch in range(C)}

    per_t  = {t:  {k: float(raw_tc[k][t, :].mean()) for k in keys}
              for t in range(T)}

    overall = {k: float(raw_tc[k].mean()) for k in keys}

    return {
        "per_step_per_channel": per_tc,
        "per_channel":          per_ch,
        "per_step":             per_t,
        "overall":              overall,
    }


# ============================================================
# 核心：批量推理并在样本维度累积原始指标
# ============================================================

def evaluate_split(
    model,
    dataset,
    sample_indices: list,
    pred_steps:     int,
    n_channels:     int,
    device,
    split_name:     str = "训练集",
) -> dict:
    """
    对 sample_indices 中的每个样本执行推理，逐样本累积 [T, C] 指标矩阵，
    最终对所有样本取均值，返回聚合后的 metrics dict。
    """
    n = len(sample_indices)
    print(f"\n{'='*65}")
    print(f"[{split_name}] 共 {n} 个样本，开始批量评估 …")
    print(f"{'='*65}")

    # 用于累积的求和矩阵，形状 [T, C]
    keys        = ["RMSE", "MAE", "R2", "SSIM"]
    accum       = {k: np.zeros((pred_steps, n_channels)) for k in keys}
    valid_count = 0   # 实际成功计算的样本数

    for i, idx in enumerate(sample_indices):
        try:
            x0, target_norm = dataset[idx]
            if target_norm is None:
                print(f"  样本 #{idx:04d} 无真实目标，跳过。")
                continue

            pred_norm   = run_inference(model, x0, device, pred_steps)
            pred_denorm = denormalize(pred_norm,   dataset)
            tgt_denorm  = denormalize(target_norm, dataset)

            raw = compute_metrics_raw(pred_denorm, tgt_denorm)
            for k in keys:
                accum[k] += raw[k]
            valid_count += 1

            # 每 10 个样本打印一次进度
            if (i + 1) % 10 == 0 or (i + 1) == n:
                rmse_mean = float(accum["RMSE"].mean()) / valid_count
                print(f"  进度 {i+1:>3}/{n}  "
                      f"（已完成 {valid_count} 个，当前累积均值 RMSE={rmse_mean:.6f}）")

        except Exception as e:
            print(f"  样本 #{idx:04d} 推理失败：{e}")

    if valid_count == 0:
        raise RuntimeError(f"[{split_name}] 无任何有效样本，无法计算指标。")

    # 对所有有效样本取均值
    avg = {k: accum[k] / valid_count for k in keys}
    print(f"\n[{split_name}] 有效样本数：{valid_count}/{n}")

    return aggregate_from_raw(avg)


# ============================================================
# 控制台打印（与原版相同）
# ============================================================

def print_metrics_summary(metrics, pred_steps, n_channels, title=""):
    if title:
        print(f"\n{'#'*72}")
        print(f"  {title}")
        print(f"{'#'*72}")

    print("\n" + "=" * 72)
    print("全局指标（所有时间步 × 所有通道均值）")
    print("=" * 72)
    ov = metrics["overall"]
    for name, val in ov.items():
        print(f"  {name:<6}: {val:.6f}")

    print("\n" + "=" * 72)
    print("逐通道指标（时间步均值）")
    print(f"{'通道':>6}  {'RMSE':>10}  {'MAE':>10}  {'R²':>10}  {'SSIM':>10}")
    print("-" * 72)
    for ch in range(n_channels):
        m = metrics["per_channel"][ch]
        print(f"  ch{ch:02d}  {m['RMSE']:>10.6f}  {m['MAE']:>10.6f}  "
              f"{m['R2']:>10.6f}  {m['SSIM']:>10.6f}")

    print("\n" + "=" * 72)
    print("逐时间步指标（通道均值）")
    print(f"{'步':>5}  {'RMSE':>10}  {'MAE':>10}  {'R²':>10}  {'SSIM':>10}")
    print("-" * 72)
    for t in range(pred_steps):
        m = metrics["per_step"][t]
        print(f"  t{t+1:02d}  {m['RMSE']:>10.6f}  {m['MAE']:>10.6f}  "
              f"{m['R2']:>10.6f}  {m['SSIM']:>10.6f}")
    print("=" * 72 + "\n")


# ============================================================
# Excel 保存（支持多个集合写入不同文件）
# ============================================================

def save_metrics_excel(
    metrics:    dict,
    pred_steps: int,
    n_channels: int,
    save_path:  str,
    title:      str = "",
):
    """
    将单个集合（训练集或测试集）的指标保存为 Excel。
    Sheet 结构：全局摘要 / 逐通道 / 逐时间步 /
                RMSE_矩阵 / MAE_矩阵 / R2_矩阵 / SSIM_矩阵
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        from openpyxl.formatting.rule import ColorScaleRule
    except ImportError:
        print("[导出] openpyxl 未安装，跳过。")
        return

    H_FONT   = Font(bold=True, color="FFFFFF", size=10)
    H_FILL_B = PatternFill("solid", start_color="1F497D")
    H_FILL_M = PatternFill("solid", start_color="4472C4")
    H_FILL_G = PatternFill("solid", start_color="375623")
    H_FILL_R = PatternFill("solid", start_color="833C00")
    D_FONT   = Font(size=9)
    thin     = Side(style="thin", color="D9D9D9")
    BORDER   = Border(left=thin, right=thin, top=thin, bottom=thin)
    CENTER   = Alignment(horizontal="center", vertical="center")

    METRIC_FILLS = {"RMSE": H_FILL_R, "MAE": H_FILL_R,
                    "R2":   H_FILL_G, "SSIM": H_FILL_G}

    wb = openpyxl.Workbook()

    # ── Sheet 1：全局摘要 ────────────────────────────────────────
    ws = wb.active
    ws.title = "全局摘要"
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 16
    if title:
        ws.cell(row=1, column=1, value=title).font = Font(bold=True, size=11)
        offset = 2
    else:
        offset = 1

    hdr_row = offset
    for ci, h in enumerate(["指标", "均值"], start=1):
        c = ws.cell(row=hdr_row, column=ci, value=h)
        c.font = H_FONT; c.fill = H_FILL_B; c.alignment = CENTER; c.border = BORDER

    for ri, (metric, val) in enumerate(metrics["overall"].items(), start=hdr_row+1):
        lc = ws.cell(row=ri, column=1, value=metric)
        lc.font = Font(bold=True, color="FFFFFF", size=10)
        lc.fill = METRIC_FILLS.get(metric, H_FILL_M)
        lc.alignment = CENTER; lc.border = BORDER
        vc = ws.cell(row=ri, column=2, value=round(val, 8))
        vc.font = D_FONT; vc.alignment = CENTER
        vc.border = BORDER; vc.number_format = "0.000000"

    # ── 通用：写汇总表（逐通道 / 逐步）──────────────────────────
    def _write_summary_sheet(ws_new, sheet_title, row_label_fn,
                             n_rows, data_fn, is_error_metric_fn):
        ws_new.title = sheet_title
        headers = [sheet_title.split("（")[0], "RMSE", "MAE", "R²", "SSIM"]
        widths  = [10, 14, 14, 14, 14]
        for ci, (h, w) in enumerate(zip(headers, widths), start=1):
            c = ws_new.cell(row=1, column=ci, value=h)
            c.font = H_FONT; c.fill = H_FILL_B
            c.alignment = CENTER; c.border = BORDER
            ws_new.column_dimensions[get_column_letter(ci)].width = w

        for ri in range(n_rows):
            row = ri + 2
            lc = ws_new.cell(row=row, column=1, value=row_label_fn(ri))
            lc.font = Font(bold=True, color="FFFFFF", size=9)
            lc.fill = H_FILL_M; lc.alignment = CENTER; lc.border = BORDER
            for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
                c = ws_new.cell(row=row, column=ci,
                                value=round(data_fn(ri)[key], 8))
                c.font = D_FONT; c.alignment = CENTER
                c.border = BORDER; c.number_format = "0.000000"

        ws_new.freeze_panes = "B2"
        for ci, key in enumerate(["RMSE", "MAE", "R2", "SSIM"], start=2):
            col_l = get_column_letter(ci)
            rng = f"{col_l}2:{col_l}{n_rows+1}"
            bad, good = ("F8696B", "63BE7B") if is_error_metric_fn(key) \
                        else ("63BE7B", "F8696B")
            ws_new.conditional_formatting.add(rng, ColorScaleRule(
                start_type="min",  start_color=good,
                mid_type="percentile", mid_value=50, mid_color="FFEB84",
                end_type="max",    end_color=bad,
            ))

    _write_summary_sheet(
        wb.create_sheet(), "逐通道（时间步均值）",
        lambda ch: f"ch{ch:02d}", n_channels,
        lambda ch: metrics["per_channel"][ch],
        lambda k: k in ("RMSE", "MAE"),
    )
    _write_summary_sheet(
        wb.create_sheet(), "逐时间步（通道均值）",
        lambda t: f"t{t+1:02d}", pred_steps,
        lambda t: metrics["per_step"][t],
        lambda k: k in ("RMSE", "MAE"),
    )

    # ── Sheet 4-7：各指标 [T×C] 矩阵 ────────────────────────────
    def _write_matrix(ws_new, metric_key, display_name):
        ws_new.title = f"{display_name}_矩阵"
        ws_new.column_dimensions["A"].width = 8
        for ch in range(n_channels):
            c = ws_new.cell(row=1, column=ch+2, value=f"ch{ch:02d}")
            c.font = H_FONT; c.fill = H_FILL_B
            c.alignment = CENTER; c.border = BORDER
            ws_new.column_dimensions[get_column_letter(ch+2)].width = 10

        for t in range(pred_steps):
            row = t + 2
            lc = ws_new.cell(row=row, column=1, value=f"t{t+1:02d}")
            lc.font = Font(bold=True, color="FFFFFF", size=9)
            lc.fill = H_FILL_M; lc.alignment = CENTER; lc.border = BORDER
            for ch in range(n_channels):
                v = metrics["per_step_per_channel"][(t, ch)][metric_key]
                c = ws_new.cell(row=row, column=ch+2, value=round(float(v), 8))
                c.font = D_FONT; c.alignment = CENTER
                c.border = BORDER; c.number_format = "0.000000"

        ws_new.freeze_panes = "B2"
        data_rng = f"B2:{get_column_letter(n_channels+1)}{pred_steps+1}"
        bad, good = ("F8696B", "63BE7B") if metric_key in ("RMSE","MAE") \
                    else ("63BE7B", "F8696B")
        ws_new.conditional_formatting.add(data_rng, ColorScaleRule(
            start_type="min",  start_color=good,
            mid_type="percentile", mid_value=50, mid_color="FFEB84",
            end_type="max",    end_color=bad,
        ))

    for key, name in [("RMSE","RMSE"),("MAE","MAE"),("R2","R2"),("SSIM","SSIM")]:
        _write_matrix(wb.create_sheet(), key, name)

    wb.save(save_path)
    print(f"[导出] {save_path}")
    print(f"       Sheet：全局摘要 / 逐通道 / 逐时间步 / "
          f"RMSE_矩阵 / MAE_矩阵 / R2_矩阵 / SSIM_矩阵")


# ============================================================
# 主入口：分训练集 / 测试集批量评估
# ============================================================

def run_split_evaluation(
    checkpoint_path: str  = "./checkpoints/best_model.pt",
    temporal_path:   str  = "./soil_samples.pt",
    static_paths:    list = None,
    static_names:    list = None,
    output_dir:      str  = "./eval_output",
    train_indices:   list = None,   # None → 自动取 [0, 80)
    test_indices:    list = None,   # None → 自动取 [80, 100)
    out_channels:    int  = 35,
    hidden_channels: int  = 64,
    latent_channels: int  = 48,
    num_layers:      int  = 2,
    pred_steps:      int  = 35,
    use_static:      bool = True,
    normalize:       bool = True,
    device_str:      str  = "auto",
):
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available())
        else ("cpu" if device_str == "auto" else device_str)
    )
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
    total_samples = len(dataset)
    print(f"[数据] 数据集总样本数：{total_samples}")

    # ── 自动切分索引 ─────────────────────────────────────────────
    if train_indices is None:
        train_indices = list(range(0, min(80, total_samples)))
    if test_indices is None:
        test_indices  = list(range(80, total_samples))

    print(f"[划分] 训练集：{len(train_indices)} 个样本  "
          f"（idx {train_indices[0]}~{train_indices[-1]}）")
    print(f"[划分] 测试集：{len(test_indices)} 个样本  "
          f"（idx {test_indices[0]}~{test_indices[-1]}）")

    # ── 模型 ─────────────────────────────────────────────────────
    actual_in = dataset[0][0].shape[0]
    model = load_model(checkpoint_path, dict(
        in_channels=actual_in, out_channels=out_channels,
        hidden_channels=hidden_channels, latent_channels=latent_channels,
        num_layers=num_layers, pred_steps=pred_steps, use_attention=True,
    ), device)

    # ── 训练集评估 ───────────────────────────────────────────────
    metrics_train = evaluate_split(
        model, dataset, train_indices,
        pred_steps, out_channels, device,
        split_name="训练集",
    )
    print_metrics_summary(metrics_train, pred_steps, out_channels,
                          title="训练集指标汇总（前 80 个样本均值）")
    save_metrics_excel(
        metrics_train, pred_steps, out_channels,
        save_path=os.path.join(output_dir, "metrics_train.xlsx"),
        title="训练集（前 80 个样本均值）",
    )

    # ── 测试集评估 ───────────────────────────────────────────────
    metrics_test = evaluate_split(
        model, dataset, test_indices,
        pred_steps, out_channels, device,
        split_name="测试集",
    )
    print_metrics_summary(metrics_test, pred_steps, out_channels,
                          title="测试集指标汇总（后 20 个样本均值）")
    save_metrics_excel(
        metrics_test, pred_steps, out_channels,
        save_path=os.path.join(output_dir, "metrics_test.xlsx"),
        title="测试集（后 20 个样本均值）",
    )

    # ── 对比摘要 ────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("训练集 vs 测试集  全局指标对比")
    print(f"{'指标':>6}  {'训练集':>12}  {'测试集':>12}  {'差值(测-训)':>14}")
    print("-" * 55)
    for key in ["RMSE", "MAE", "R2", "SSIM"]:
        tr = metrics_train["overall"][key]
        te = metrics_test["overall"][key]
        print(f"  {key:<5}  {tr:>12.6f}  {te:>12.6f}  {te-tr:>+14.6f}")
    print("=" * 55)
    print(f"\n[完成] 结果已保存至 {os.path.abspath(output_dir)}/")


# ============================================================
# 入口配置
# ============================================================

if __name__ == "__main__":

    CHECKPOINT = "./checkpoints1/best_model.pt"
    TEMPORAL   = "./effstr_pmin_samples.pt"
    OUTPUT_DIR = "./eval_output1"

    STATIC_PATHS = [
        "./perm_processed/all_perm_samples.pt",
        "./por_processed/all_por_samples.pt",
        "./features.pt",
    ]
    STATIC_NAMES = ["渗透率", "孔隙度", "第三场"]

    run_split_evaluation(
        checkpoint_path = CHECKPOINT,
        temporal_path   = TEMPORAL,
        static_paths    = STATIC_PATHS,
        static_names    = STATIC_NAMES,
        output_dir      = OUTPUT_DIR,
        # train_indices / test_indices 留 None → 自动 [0,80) / [80,100)
        out_channels    = 35,
        hidden_channels = 64,
        latent_channels = 48,
        num_layers      = 2,
        pred_steps      = 35,
        use_static      = True,
        normalize       = True,
        device_str      = "auto",
    )
