"""
GRDECL 文件批量解析与合并脚本（低内存版）—— EFFSTR_PMIN 属性
优化策略：
  1. 遍历 INPUT_DIR 下所有文件，每个文件独立处理后立即保存中间 .npy，随即释放内存
  2. 最终合并阶段：逐个加载中间文件，用预分配的 numpy 数组写入，避免内存翻倍
  3. 解析时逐行流式读取，不一次性 readlines 整个大文件

数据处理逻辑（与 Stress_visualization.py 保持一致）：
  - 原始网格: 91×85（NX_RAW × NY_RAW）
  - 只保留第 16～50 层（1-based），共 35 层
  - 上下左右各裁剪 9 个网格 → 最终单层尺寸: 73×67（NX × NY）
  最终形状: [总样本数, 时间步长, 35, 67, 73]

关键词: Property name in Petrel : EFFSTR_PMIN, timestep: 5月 01,2023 00:00:00
"""

import os
import re
import gc
import glob
import torch
import numpy as np
from collections import OrderedDict


# ──────────────────────────── 配置区 ────────────────────────────
INPUT_DIR = "./地应力"                     # GRDECL 文件所在目录
OUTPUT_FILE = "effstr_pmin_samples.pt"
INTERMEDIATE_DIR = "./intermediate"

# ── 原始网格尺寸（与 Stress_visualization.py 一致）──
NX_RAW, NY_RAW = 91, 85
LAYER_SIZE_RAW = NX_RAW * NY_RAW    # 7735，每层原始值数量

# ── 层范围（1-based，与 Stress_visualization.py 一致）──
LAYER_START = 16
LAYER_END   = 50
NUM_LAYERS  = LAYER_END - LAYER_START + 1  # 35 层

# ── 空间裁剪（与 Stress_visualization.py 一致）──
CROP_TOP    = 9
CROP_BOTTOM = 9
CROP_LEFT   = 9
CROP_RIGHT  = 9

# ── 裁剪后的最终网格尺寸 ──
NX = NX_RAW - CROP_LEFT - CROP_RIGHT   # 73
NY = NY_RAW - CROP_TOP  - CROP_BOTTOM  # 67

SAMPLE_START_TS = "5月 01,2023 00:00:00"
SAMPLE_END_TS   = "5月 01,2026 00:00:00"

# 匹配 EFFSTR_PMIN 属性头，格式示例：
# -- Property name in Petrel : EFFSTR_PMIN, timestep: 5月 01,2023 00:00:00
HEADER_PATTERN = re.compile(
    r"--\s*Property\s+name\s+in\s+Petrel\s*:\s*EFFSTR_PMIN\s*,\s*timestep:\s*(.+)"
)


# ──────────────────────────── 工具函数 ────────────────────────────

def expand_grdecl_values(tokens):
    """展开 GRDECL 格式中的重复值表示，如 '58*0' → 58 个 0.0"""
    values = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if "*" in token:
            parts = token.split("*")
            count = int(parts[0])
            value = float(parts[1])
            values.extend([value] * count)
        else:
            values.append(float(token))
    return values


def parse_grdecl_file_streaming(filepath):
    """
    流式解析 GRDECL 文件（逐行读取，不一次性加载全部内容到内存）。
    解析目标属性: EFFSTR_PMIN
    返回: list of (timestamp_str, np.ndarray)  ← 每个数组为该时间步的原始一维数据
    """
    print(f"  正在读取: {filepath}")
    timesteps = []

    with open(filepath, "r", encoding="gbk", errors="replace") as f:
        current_timestamp = None
        raw_tokens = []
        reading_data = False
        skip_keyword = True

        for line in f:
            stripped = line.strip()

            match = HEADER_PATTERN.match(stripped)
            if match:
                if current_timestamp is not None and raw_tokens:
                    values = expand_grdecl_values(raw_tokens)
                    timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))
                    raw_tokens = []

                current_timestamp = match.group(1).strip()
                reading_data = False
                skip_keyword = True
                continue

            if current_timestamp is not None and skip_keyword:
                if stripped == "" or stripped.startswith("--"):
                    continue
                if re.match(r"^[A-Za-z_]+$", stripped):
                    continue
                skip_keyword = False
                reading_data = True

            if reading_data and current_timestamp is not None:
                if stripped == "/":
                    values = expand_grdecl_values(raw_tokens)
                    timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))
                    raw_tokens = []
                    current_timestamp = None
                    reading_data = False
                    continue

                if stripped.startswith("--") and HEADER_PATTERN.match(stripped):
                    values = expand_grdecl_values(raw_tokens)
                    timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))
                    raw_tokens = []

                    new_match = HEADER_PATTERN.match(stripped)
                    current_timestamp = new_match.group(1).strip()
                    reading_data = False
                    skip_keyword = True
                    continue

                end_flag = False
                if stripped.endswith("/"):
                    stripped = stripped[:-1].strip()
                    end_flag = True

                if stripped:
                    raw_tokens.extend(stripped.split())

                if end_flag:
                    values = expand_grdecl_values(raw_tokens)
                    timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))
                    raw_tokens = []
                    current_timestamp = None
                    reading_data = False

        if current_timestamp is not None and raw_tokens:
            values = expand_grdecl_values(raw_tokens)
            timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))

    print(f"    → 共解析到 {len(timesteps)} 个 EFFSTR_PMIN 时间步")
    return timesteps


def select_and_crop_layers(data_1d):
    """
    将一维原始数据切分为多层，筛选第 LAYER_START～LAYER_END 层，
    再对每层做上下左右各 9 个网格的空间裁剪。
    与 Stress_visualization.py 中 crop_grid() 逻辑完全对应。

    输入 : 长度为 N × NY_RAW × NX_RAW 的一维数组
    输出 : np.ndarray，形状 (NUM_LAYERS, NY, NX) = (35, 67, 73)
    """
    total = len(data_1d)
    if total % LAYER_SIZE_RAW != 0:
        print(f"    ⚠ 数据长度 {total} 不能被 {LAYER_SIZE_RAW} 整除，"
              f"余 {total % LAYER_SIZE_RAW} 个值将被截断。")
    num_layers_total = total // LAYER_SIZE_RAW

    cropped_layers = []
    for i in range(num_layers_total):
        layer_num = i + 1  # 1-based

        if layer_num < LAYER_START or layer_num > LAYER_END:
            continue

        chunk = data_1d[i * LAYER_SIZE_RAW : (i + 1) * LAYER_SIZE_RAW]
        grid = chunk.reshape(NY_RAW, NX_RAW)

        grid_cropped = grid[
            CROP_TOP : NY_RAW - CROP_BOTTOM,
            CROP_LEFT : NX_RAW - CROP_RIGHT
        ]  # → (67, 73)

        cropped_layers.append(grid_cropped)

    if not cropped_layers:
        return np.empty((0, NY, NX), dtype=np.float32)

    return np.stack(cropped_layers, axis=0)  # (NUM_LAYERS, NY, NX)


def group_into_samples(all_timesteps):
    """将时间步序列按起止时间步分组为样本。"""
    samples = []
    current_sample = None

    for ts_str, data in all_timesteps:
        if SAMPLE_START_TS in ts_str:
            current_sample = [(ts_str, data)]
        elif current_sample is not None:
            current_sample.append((ts_str, data))
            if SAMPLE_END_TS in ts_str:
                samples.append(current_sample)
                current_sample = None

    if current_sample is not None and len(current_sample) > 1:
        print(f"  ⚠ 发现一个未闭合的样本（{len(current_sample)} 个时间步），仍然保留。")
        samples.append(current_sample)

    return samples


def process_single_file(filepath, save_path):
    """
    处理单个 GRDECL 文件：
      解析 EFFSTR_PMIN → 划分样本 → 筛层 + 裁剪 → 保存中间 .npy
    返回: (样本数, 数组形状) 或 (0, None)
    """
    ts_list = parse_grdecl_file_streaming(filepath)
    if not ts_list:
        print(f"  ⚠ 文件中未解析到任何 EFFSTR_PMIN 数据，跳过。")
        return 0, None

    print(f"  文件共计 {len(ts_list)} 个 EFFSTR_PMIN 时间步。")

    samples = group_into_samples(ts_list)
    del ts_list
    gc.collect()

    print(f"  划分出 {len(samples)} 个样本。")
    if not samples:
        print(f"  ⚠ 未能划分出任何样本，跳过。")
        return 0, None

    sample_arrays = []
    sample_shape = None

    for idx, sample in enumerate(samples):
        timestep_layers = []
        for ts_str, data in sample:
            layers = select_and_crop_layers(data)
            if layers.shape[0] == 0:
                print(f"    ⚠ 时间步 '{ts_str}' 未找到有效层，跳过该时间步。")
                continue
            timestep_layers.append(layers)

        if not timestep_layers:
            print(f"  ⚠ 样本 {idx + 1} 无有效时间步，跳过。")
            continue

        sample_np = np.stack(timestep_layers, axis=0)  # (T, NUM_LAYERS, NY, NX)
        print(f"  样本 {idx + 1}: 形状 {sample_np.shape}  "
              f"(时间步, 层数={NUM_LAYERS}, {NY}, {NX})")

        if sample_shape is None:
            sample_shape = sample_np.shape
        sample_arrays.append(sample_np)

        del timestep_layers
        gc.collect()

    if not sample_arrays:
        return 0, None

    file_data = np.stack(sample_arrays, axis=0)  # (N, T, NUM_LAYERS, NY, NX)
    num_samples = file_data.shape[0]

    np.save(save_path, file_data)
    print(f"  ✓ 中间结果已保存: {save_path}（{num_samples} 个样本，形状 {file_data.shape}）")

    shape_info = file_data.shape
    del file_data, sample_arrays, samples
    gc.collect()

    return num_samples, shape_info


# ──────────────────────────── 主流程 ────────────────────────────

def main():
    os.makedirs(INTERMEDIATE_DIR, exist_ok=True)

    # 遍历 INPUT_DIR 下所有文件（与 Stress_visualization.py 相同）
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*")))
    # 过滤掉目录，只保留文件
    files = [f for f in files if os.path.isfile(f)]

    if not files:
        print(f"[错误] 未在 '{INPUT_DIR}' 目录下找到任何文件。")
        return

    # ═══════ 第一阶段：逐文件处理 ═══════
    print("=" * 70)
    print("第一阶段：逐文件独立处理（处理完一个即释放内存）")
    print(f"目标属性  : EFFSTR_PMIN")
    print(f"原始网格  : {NX_RAW} × {NY_RAW}")
    print(f"保留层    : 第 {LAYER_START}～{LAYER_END} 层（共 {NUM_LAYERS} 层）")
    print(f"空间裁剪  : 上下各 {CROP_TOP}，左右各 {CROP_LEFT} 个网格")
    print(f"裁剪后尺寸: {NY} × {NX}（NY × NX）")
    print(f"样本起止  : {SAMPLE_START_TS}  →  {SAMPLE_END_TS}")
    print(f"找到 {len(files)} 个文件，开始处理...")
    print("=" * 70)

    file_info = []

    for file_idx, filepath in enumerate(files):
        filename = os.path.basename(filepath)
        base_name = os.path.splitext(filename)[0]
        inter_save_path = os.path.join(INTERMEDIATE_DIR, f"effstr_pmin_{base_name}.npy")

        print(f"\n{'─' * 60}")
        print(f"[{file_idx + 1}/{len(files)}] 处理文件: {filename}")
        print(f"{'─' * 60}")

        num_samples, shape_info = process_single_file(filepath, inter_save_path)

        if num_samples > 0:
            file_info.append((inter_save_path, num_samples, shape_info, filename))

        gc.collect()

    # ═══════ 第二阶段：低内存合并 ═══════
    print("\n" + "=" * 70)
    print("第二阶段：逐个加载中间文件，拼接合并")
    print("=" * 70)

    if not file_info:
        print("错误：所有文件均未产生有效样本，无法合并。")
        return

    total_samples = sum(info[1] for info in file_info)
    all_shapes = set(info[2][1:] for info in file_info)

    print(f"\n各文件贡献样本数：")
    print(f"{'─' * 50}")
    for path, n, shape, fname in file_info:
        print(f"  {fname:25s} → {n:3d} 个样本，单样本形状 {shape[1:]}")
    print(f"{'─' * 50}")
    print(f"  {'合计':25s} → {total_samples} 个样本")

    if len(all_shapes) > 1:
        print(f"\n⚠ 各文件样本形状不一致，无法合并:")
        for s in all_shapes:
            print(f"  {s}")
        print("请检查数据。")
        return

    common_shape = file_info[0][2][1:]       # (T, NUM_LAYERS, NY, NX)
    final_shape  = (total_samples,) + common_shape
    print(f"\n最终张量形状: {final_shape}")
    print(f"  含义: (样本数, 时间步数, 层数={NUM_LAYERS}, {NY}, {NX})")

    print("正在预分配最终数组...")
    final_array = np.empty(final_shape, dtype=np.float32)

    write_idx = 0
    for path, n, shape, fname in file_info:
        print(f"  加载 {fname} ({n} 个样本)...")
        chunk = np.load(path)
        final_array[write_idx : write_idx + n] = chunk
        write_idx += n
        del chunk
        gc.collect()

    print(f"合并完成，共写入 {write_idx} 个样本。")

    # 转为 torch tensor 并保存
    all_tensor = torch.from_numpy(final_array)
    del final_array
    gc.collect()

    source_files = [os.path.basename(f) for f in files]

    save_dict = OrderedDict()
    save_dict["data"] = all_tensor
    save_dict["metadata"] = {
        "shape_description": "(num_samples, num_timesteps, num_layers, NY, NX)",
        "property_name": "EFFSTR_PMIN",
        "num_samples": all_tensor.shape[0],
        "num_timesteps": all_tensor.shape[1],
        "num_layers": all_tensor.shape[2],
        "layer_range": f"{LAYER_START}~{LAYER_END}",
        "grid_raw_nx": NX_RAW,
        "grid_raw_ny": NY_RAW,
        "crop_top": CROP_TOP,
        "crop_bottom": CROP_BOTTOM,
        "crop_left": CROP_LEFT,
        "crop_right": CROP_RIGHT,
        "grid_nx": NX,
        "grid_ny": NY,
        "start_timestep": SAMPLE_START_TS,
        "end_timestep": SAMPLE_END_TS,
        "source_files": source_files,
    }

    output_path = os.path.join(INPUT_DIR, OUTPUT_FILE)
    torch.save(save_dict, output_path)

    print(f"\n{'=' * 70}")
    print(f"✓ 最终合并结果已保存至: {output_path}")
    print(f"  张量形状: {tuple(all_tensor.shape)}")
    print(f"  含义: (样本数={all_tensor.shape[0]}, "
          f"时间步数={all_tensor.shape[1]}, "
          f"层数={all_tensor.shape[2]}, "
          f"{NY}, {NX})")
    print(f"  属性: EFFSTR_PMIN  |  保留层: 第{LAYER_START}~{LAYER_END}层  "
          f"|  裁剪: 上下左右各 {CROP_TOP} 格")
    print(f"  dtype: {all_tensor.dtype}")
    print(f"{'=' * 70}")

    del all_tensor
    gc.collect()


if __name__ == "__main__":
    main()

