"""
GRDECL 文件批量解析与合并脚本（低内存版）
优化策略：
  1. 每个 GRDECL 文件独立处理后立即保存中间 .pt，随即释放内存
  2. 最终合并阶段：逐个加载中间文件，用预分配的 numpy 数组写入，避免内存翻倍
  3. 解析时逐行流式读取，不一次性 readlines 整个大文件
  最终形状: [总样本数, 时间步长, 层数, 67, 73]
"""

import os
import re
import gc
import torch
import numpy as np
from collections import OrderedDict


# ──────────────────────────── 配置区 ────────────────────────────
INPUT_DIR = "./"                     # GRDECL 文件所在目录
NX, NY = 73, 67
LAYER_SIZE = NX * NY                 # 4891
OUTPUT_FILE = "soil_samples.pt"
INTERMEDIATE_DIR = "./intermediate"

FILE_LIST = [
    #"0001-0010.GRDECL",-1
    #"0011-0020.GRDECL",-1
    #"0021-0030.GRDECL",-1
    #"0031-0035.GRDECL",-1
    #"0036-0040.GRDECL",-1
    #"0041-0050.GRDECL",-1
    #"0051-0075.GRDECL",-1
    "0076-0085.GRDECL",
    #"0086-0100.GRDECL",-1
]

SAMPLE_START_TS = "6月 01,2023 00:00:00"
SAMPLE_END_TS   = "5月 01,2026 00:00:00"

HEADER_PATTERN = re.compile(
    r"--\s*Property\s+name\s+in\s+Petrel\s*:\s*Oil\s+saturation\s*\(SOIL\)\s*,\s*timestep:\s*(.+)"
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
    返回: list of (timestamp_str, np.ndarray)
    """
    print(f"  正在读取: {filepath}")
    timesteps = []

    with open(filepath, "r", encoding="gbk", errors="replace") as f:
        current_timestamp = None
        raw_tokens = []
        reading_data = False
        skip_keyword = True  # 刚匹配到头部后，需要跳过关键字行

        for line in f:
            stripped = line.strip()

            # 尝试匹配 SOIL 属性头
            match = HEADER_PATTERN.match(stripped)
            if match:
                # 如果之前正在收集数据，先保存上一个时间步
                if current_timestamp is not None and raw_tokens:
                    values = expand_grdecl_values(raw_tokens)
                    timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))
                    raw_tokens = []

                current_timestamp = match.group(1).strip()
                reading_data = False
                skip_keyword = True
                continue

            # 处于头部之后、数据之前的过渡区
            if current_timestamp is not None and skip_keyword:
                if stripped == "" or stripped.startswith("--"):
                    continue
                if re.match(r"^[A-Za-z_]+$", stripped):
                    continue
                # 遇到数据行，开始收集
                skip_keyword = False
                reading_data = True

            # 正在收集数据
            if reading_data and current_timestamp is not None:
                if stripped == "/":
                    # 本时间步数据结束
                    values = expand_grdecl_values(raw_tokens)
                    timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))
                    raw_tokens = []
                    current_timestamp = None
                    reading_data = False
                    continue

                if stripped.startswith("--") and HEADER_PATTERN.match(stripped):
                    # 遇到下一个头部，保存当前并重新处理这行（回退逻辑通过下次循环处理）
                    # 这里直接保存，下一次循环会匹配到新头部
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

        # 文件结尾如果还有未保存的数据
        if current_timestamp is not None and raw_tokens:
            values = expand_grdecl_values(raw_tokens)
            timesteps.append((current_timestamp, np.array(values, dtype=np.float32)))

    print(f"    → 共解析到 {len(timesteps)} 个 SOIL 时间步")
    return timesteps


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


def reshape_to_layers(data_1d):
    """将一维数据按 73×67 切分成多层，返回 (num_layers, NY, NX)。"""
    total = len(data_1d)
    if total % LAYER_SIZE != 0:
        print(f"    ⚠ 数据长度 {total} 不能被 {LAYER_SIZE} 整除，"
              f"余 {total % LAYER_SIZE} 个值将被截断。")
    num_layers = total // LAYER_SIZE
    trimmed = data_1d[: num_layers * LAYER_SIZE]
    return trimmed.reshape(num_layers, NY, NX)


def process_single_file(filepath, save_path):
    """
    处理单个 GRDECL 文件：解析 → 划分样本 → reshape → 保存中间 .pt
    返回: (样本数, 单样本形状) 或 (0, None)
    """
    # 1. 流式解析
    ts_list = parse_grdecl_file_streaming(filepath)
    if not ts_list:
        print(f"  ⚠ 文件中未解析到任何 SOIL 数据，跳过。")
        return 0, None

    print(f"  文件共计 {len(ts_list)} 个 SOIL 时间步。")

    # 2. 划分样本
    samples = group_into_samples(ts_list)
    # 解析完毕后释放原始时间步列表（样本中已保存了引用）
    del ts_list
    gc.collect()

    print(f"  划分出 {len(samples)} 个样本。")
    if not samples:
        print(f"  ⚠ 未能划分出任何样本，跳过。")
        return 0, None

    # 3. 逐样本 reshape，转为 numpy 数组后立即保存
    sample_arrays = []
    sample_shape = None

    for idx, sample in enumerate(samples):
        timestep_layers = []
        for ts_str, data in sample:
            layers = reshape_to_layers(data)
            timestep_layers.append(layers)

        sample_np = np.stack(timestep_layers, axis=0)  # (T, L, NY, NX)
        print(f"  样本 {idx + 1}: 形状 {sample_np.shape}")

        if sample_shape is None:
            sample_shape = sample_np.shape
        sample_arrays.append(sample_np)

        # 释放中间变量
        del timestep_layers
        gc.collect()

    # 4. 将该文件的所有样本堆叠为一个数组并保存
    file_data = np.stack(sample_arrays, axis=0)  # (N, T, L, NY, NX)
    num_samples = file_data.shape[0]

    # 保存为 numpy 格式（比 torch 更省内存开销）
    np.save(save_path, file_data)
    print(f"  ✓ 中间结果已保存: {save_path}（{num_samples} 个样本，形状 {file_data.shape}）")

    shape_info = file_data.shape
    del file_data, sample_arrays, samples
    gc.collect()

    return num_samples, shape_info


# ──────────────────────────── 主流程 ────────────────────────────

def main():
    os.makedirs(INTERMEDIATE_DIR, exist_ok=True)

    # ═══════ 第一阶段：逐文件处理 ═══════
    print("=" * 70)
    print("第一阶段：逐文件独立处理（处理完一个即释放内存）")
    print("=" * 70)

    file_info = []  # [(中间文件路径, 样本数, 形状), ...]

    for file_idx, filename in enumerate(FILE_LIST):
        filepath = os.path.join(INPUT_DIR, filename)

        if not os.path.isfile(filepath):
            print(f"\n⚠ 文件不存在，跳过: {filepath}")
            continue

        base_name = os.path.splitext(filename)[0]
        # 中间文件用 .npy 格式，加载更快更省内存
        inter_save_path = os.path.join(INTERMEDIATE_DIR, f"soil_{base_name}.npy")

        print(f"\n{'─' * 60}")
        print(f"[{file_idx + 1}/{len(FILE_LIST)}] 处理文件: {filename}")
        print(f"{'─' * 60}")

        num_samples, shape_info = process_single_file(filepath, inter_save_path)

        if num_samples > 0:
            file_info.append((inter_save_path, num_samples, shape_info, filename))

        # 强制垃圾回收
        gc.collect()

    # ═══════ 第二阶段：低内存合并 ═══════
    print("\n" + "=" * 70)
    print("第二阶段：逐个加载中间文件，拼接合并")
    print("=" * 70)

    if not file_info:
        print("错误：所有文件均未产生有效样本，无法合并。")
        return

    # 统计总样本数并校验形状一致性
    total_samples = sum(info[1] for info in file_info)
    all_shapes = set(info[2][1:] for info in file_info)  # 去掉第0维（样本数可以不同）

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

    # 取公共形状
    common_shape = file_info[0][2][1:]  # (T, L, NY, NX)
    final_shape = (total_samples,) + common_shape
    print(f"\n最终张量形状: {final_shape}  (样本数, 时间步数, 层数, {NY}, {NX})")

    # 预分配最终数组（一次性分配，避免 stack 带来的内存翻倍）
    print("正在预分配最终数组...")
    final_array = np.empty(final_shape, dtype=np.float32)

    # 逐个加载中间文件，写入对应位置
    write_idx = 0
    for path, n, shape, fname in file_info:
        print(f"  加载 {fname} ({n} 个样本)...")
        chunk = np.load(path)  # 加载 (N, T, L, NY, NX)
        final_array[write_idx: write_idx + n] = chunk
        write_idx += n
        del chunk
        gc.collect()

    print(f"合并完成，共写入 {write_idx} 个样本。")

    # 转为 torch tensor 并保存
    all_tensor = torch.from_numpy(final_array)
    del final_array
    gc.collect()

    save_dict = OrderedDict()
    save_dict["data"] = all_tensor
    save_dict["metadata"] = {
        "shape_description": "(num_samples, num_timesteps, num_layers, NY, NX)",
        "num_samples": all_tensor.shape[0],
        "num_timesteps": all_tensor.shape[1],
        "num_layers": all_tensor.shape[2],
        "grid_nx": NX,
        "grid_ny": NY,
        "start_timestep": SAMPLE_START_TS,
        "end_timestep": SAMPLE_END_TS,
        "source_files": FILE_LIST,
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
    print(f"  dtype: {all_tensor.dtype}")
    print(f"{'=' * 70}")

    del all_tensor
    gc.collect()


if __name__ == "__main__":
    main()

