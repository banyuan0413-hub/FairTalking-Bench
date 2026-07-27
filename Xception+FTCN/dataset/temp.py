import lmdb
import os
from collections import defaultdict
from tqdm import tqdm

# ===============================================================
# TODO: 请将这里的路径修改为你想要分析的 LMDB 文件夹路径
LMDB_PATH = "./datasets/lmdb/DeepDiffusion_lmdb"
# ===============================================================

def analyze_lmdb_file_types(lmdb_path):
    """
    遍历整个 LMDB 数据库，统计并报告所有文件类型的数量。
    """
    if not os.path.isdir(lmdb_path):
        print(f"错误: 路径 '{lmdb_path}' 不存在或不是一个文件夹。")
        return

    print(f"--- 正在分析 LMDB 数据库: {lmdb_path} ---")

    try:
        env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    except lmdb.Error as e:
        print(f"错误: 无法打开 LMDB 数据库。请确认路径是否正确。 LMDB Error: {e}")
        return

    file_type_counts = defaultdict(int)

    with env.begin(write=False) as txn:
        total_entries = txn.stat()['entries']
        print(f"数据库总共包含 {total_entries} 条记录。正在开始统计...")

        cursor = txn.cursor()
        
        # =========================  这里是修正后的关键代码  =========================
        # 迭代器每次只返回一个值 (key_bytes)，所以 for 循环也只接收一个变量
        iterator = cursor.iternext(keys=True, values=False)
        for key_bytes in tqdm(iterator, total=total_entries, desc="正在分析文件类型"):
        # =========================================================================
            try:
                key_str = key_bytes.decode('utf-8')
                _, ext = os.path.splitext(key_str)

                if ext:
                    file_type_counts[ext.lower()] += 1
                else:
                    file_type_counts['[无扩展名]'] += 1
            except UnicodeDecodeError:
                file_type_counts['[无法解码的键]'] += 1

    env.close()

    print("\n--- 统计结果 ---")
    if not file_type_counts:
        print("数据库为空或未找到任何文件。")
    else:
        sorted_counts = sorted(file_type_counts.items(), key=lambda item: item[1], reverse=True)
        
        print(f"{'文件类型':<20} {'数量':<10}")
        print("-" * 30)
        for file_type, count in sorted_counts:
            print(f"{file_type:<20} {count:<10}")
        print("-" * 30)

if __name__ == "__main__":
    # 如果还没安装 tqdm，请先运行: pip install tqdm
    analyze_lmdb_file_types(LMDB_PATH)