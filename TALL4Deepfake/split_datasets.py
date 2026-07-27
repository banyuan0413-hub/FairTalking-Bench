import os
import random

def split_video_level_txt(input_txt, output_dir, seed=42):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    with open(input_txt, 'r') as f:
        lines = [line.strip() for line in f if not line.startswith("#") and len(line.strip()) > 0]

    # 根据类别划分（按行末的标签）
    class_0 = [line for line in lines if line.strip().endswith(' 0')]
    class_1 = [line for line in lines if line.strip().endswith(' 1')]

    print(f"类别 0 视频数: {len(class_0)}")
    print(f"类别 1 视频数: {len(class_1)}")

    def split_class_samples(samples, ratio=(0.8, 0.1, 0.1)):
        random.shuffle(samples)
        n_total = len(samples)
        n_train = int(n_total * ratio[0])
        n_test = int(n_total * ratio[1])
        n_val = n_total - n_train - n_test
        return samples[:n_train], samples[n_train:n_train+n_test], samples[n_train+n_test:]

    # 按类别分别划分
    train_0, test_0, val_0 = split_class_samples(class_0)
    train_1, test_1, val_1 = split_class_samples(class_1)

    # 合并后排序
    train_set = sorted(train_0 + train_1)
    test_set = sorted(test_0 + test_1)
    val_set = sorted(val_0 + val_1)

    print(f"训练集: {len(train_set)} 视频")
    print(f"测试集: {len(test_set)} 视频")
    print(f"验证集: {len(val_set)} 视频")

    # 写入文件
    def save_split(split_lines, filename):
        with open(os.path.join(output_dir, filename), 'w') as f:
            f.write("# absolute_video_folder_path start_frame end_frame label\n")
            for line in split_lines:
                f.write(line + '\n')

    save_split(train_set, 'train_split.txt')
    save_split(test_set, 'test_split.txt')
    save_split(val_set, 'val_split.txt')

    print(f"\n✅ 按视频划分完成，文件保存在：{output_dir}")


if __name__ == '__main__':
    input_train_txt = 'train_video_level.txt'  # 替换为你的路径
    output_directory = 'video_splits'          # 输出文件夹
    split_video_level_txt(input_train_txt, output_directory)
