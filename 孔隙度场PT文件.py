import os
import glob
import numpy as np
import torch

# ======================== 参数配置 ========================
INPUT_DIR = "por_sets"
OUTPUT_DIR = "por_processed"
NX, NY, NZ = 73, 67, 35        # 每层 73×67，共 35 层
HEADER_LINES = 3
MISSING_VALUE = -99
FILL_VALUE = 0               # 缺失值/非正值的填充值


def read_por_file(filepath):
    """读取单个 POR 文件，返回 shape=(NZ, NY, NX) 的 numpy 数组。"""
    with open(filepath, 'r') as f:
        lines = f.readlines()

    data_lines = lines[HEADER_LINES:]
    values = []
    for line in data_lines:
        for token in line.strip().split():
            try:
                values.append(float(token))
            except ValueError:
                continue

    values = np.array(values, dtype=np.float32)
    expected = NX * NY * NZ

    if len(values) < expected:
        print(f"  [警告] {filepath} 数据量不足: 期望 {expected}，实际 {len(values)}，跳过")
        return None

    if len(values) > expected:
        print(f"  [提示] {filepath} 数据量({len(values)})超出预期({expected})，仅取前 {expected} 个值")

    chunk = values[:expected]
    grid_3d = chunk.reshape((NZ, NY, NX))

    # 处理缺失值和非正值
    grid_3d[grid_3d == MISSING_VALUE] = FILL_VALUE
    grid_3d[grid_3d <= 0] = FILL_VALUE

    return grid_3d


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*")))
    if not files:
        print(f"[错误] 未在 '{INPUT_DIR}' 目录下找到任何文件。")
        return

    print(f"找到 {len(files)} 个文件，开始处理...\n")

    all_tensors = []

    for idx, filepath in enumerate(files):
        filename = os.path.basename(filepath)
        print(f"  [{idx+1}/{len(files)}] {filename}")

        grid_3d = read_por_file(filepath)
        if grid_3d is None:
            continue

        tensor = torch.from_numpy(grid_3d)  # shape: (35, 67, 73)

        # 每个样本单独保存
        save_path = os.path.join(OUTPUT_DIR, f"{filename}.pt")
        torch.save(tensor, save_path)

        all_tensors.append(tensor)

    # 所有样本合并保存
    if all_tensors:
        stacked = torch.stack(all_tensors, dim=0)  # (N, 35, 67, 73)
        merged_path = os.path.join(OUTPUT_DIR, "all_por_samples.pt")
        torch.save(stacked, merged_path)
        print(f"\n全部样本合并张量 shape: {stacked.shape}")
        print(f"已保存至: {merged_path}")

    print(f"\n完成！共处理 {len(all_tensors)} 个样本，结果保存在 '{OUTPUT_DIR}/' 目录下。")


if __name__ == "__main__":
    main()
