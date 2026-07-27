"""
简化的视频帧提取工具
从指定文件夹及其子文件夹中提取所有mp4视频的帧

Usage: python extract_frames.py --data_path ##path_for_dataset##/
"""
import os
from os.path import join
import argparse
import subprocess
import cv2
from tqdm import tqdm


def extract_frames(video_path, output_path, max_frames=300, method='cv2'):
    """提取视频帧到指定目录，最多提取max_frames帧"""
    os.makedirs(output_path, exist_ok=True)
    
    if method == 'ffmpeg':
        try:
            # 使用ffmpeg只提取前max_frames帧
            subprocess.check_output(
                'ffmpeg -i "{}" -vframes {} "{}" -y'.format(
                    video_path, max_frames, join(output_path, '%04d.png')),
                shell=True, stderr=subprocess.STDOUT)
            return max_frames  # ffmpeg成功时返回提取的帧数
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg failed for {video_path}: {e}")
            return 0
    elif method == 'cv2':
        reader = cv2.VideoCapture(video_path)
        if not reader.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return 0
            
        frame_num = 0
        while reader.isOpened() and frame_num < max_frames:
            success, image = reader.read()
            if not success:
                break
            cv2.imwrite(join(output_path, '{:04d}.png'.format(frame_num)), image)
            frame_num += 1
        reader.release()
        
        if frame_num == 0:
            print(f"未能从视频中提取任何帧: {video_path}")
            return 0
        else:
            print(f"成功提取 {frame_num} 帧从 {video_path}")
            return frame_num
    else:
        raise Exception('错误的提取方法: {}'.format(method))
    
    return 0


def find_all_videos(root_path):
    """递归查找所有mp4文件"""
    video_files = []
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.lower().endswith('.mp4'):
                video_files.append(os.path.join(root, file))
    return video_files


def extract_all_videos(data_path, max_frames=300, method='cv2'):
    """处理指定路径下所有子文件夹中的mp4视频"""
    if not os.path.exists(data_path):
        print(f"路径不存在: {data_path}")
        return
    
    # 查找所有mp4文件
    print(f"正在扫描路径: {data_path}")
    video_files = find_all_videos(data_path)
    
    if not video_files:
        print("未找到任何mp4文件")
        return
    
    print(f"找到 {len(video_files)} 个mp4文件")
    
    success_count = 0
    failed_count = 0
    
    # 存储标签信息
    label_info = []
    
    # 处理每个视频文件
    for video_path in tqdm(video_files, desc="处理视频"):
        # 获取视频文件的相对路径和文件名
        rel_path = os.path.relpath(video_path, data_path)
        video_dir = os.path.dirname(rel_path)
        video_name = os.path.splitext(os.path.basename(rel_path))[0]
        
        # 创建输出路径：在原文件夹下创建images文件夹，然后创建以视频名命名的子文件夹
        if video_dir:
            output_path = join(data_path, video_dir, 'images', video_name)
        else:
            output_path = join(data_path, 'images', video_name)
        
        # 提取帧
        extracted_frames = extract_frames(video_path, output_path, max_frames, method)
        if extracted_frames > 0:
            success_count += 1
            
            # 确定标签：Real文件夹为0，其他为1
            folder_name = os.path.basename(video_dir) if video_dir else os.path.basename(data_path)
            label = 0 if folder_name.lower() == 'real' else 1
            
            # 构造相对路径用于txt文件
            if video_dir:
                txt_path = f"{video_dir}/images/{video_name}"
            else:
                txt_path = f"images/{video_name}"
            
            # 记录标签信息 (路径, 开始帧, 结束帧, 标签)
            label_info.append((txt_path, 1, min(extracted_frames, max_frames), label))
        else:
            failed_count += 1
    
    # 生成train.txt文件
    txt_file_path = join(data_path, 'train.txt')
    with open(txt_file_path, 'w') as f:
        f.write("# example for train.txt\n")
        f.write("# path  |  start frame | end frame | label\n")
        for path, start_frame, end_frame, label in label_info:
            f.write(f"{path} {start_frame} {end_frame} {label}\n")
    
    print(f"\n处理完成!")
    print(f"成功: {success_count} 个视频")
    print(f"失败: {failed_count} 个视频")
    print(f"标签文件已生成: {txt_file_path}")
    print(f"包含 {len(label_info)} 条记录")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='从指定路径的所有子文件夹中提取mp4视频帧（前300帧）并生成标签文件',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--data_path', type=str, required=True,
                       help='包含mp4文件的根目录路径')
    parser.add_argument('--method', type=str, choices=['cv2', 'ffmpeg'],
                       default='cv2', help='提取帧的方法')
    parser.add_argument('--max_frames', type=int, default=300,
                       help='每个视频最多提取的帧数')
    
    args = parser.parse_args()
    
    extract_all_videos(args.data_path, args.max_frames, args.method)