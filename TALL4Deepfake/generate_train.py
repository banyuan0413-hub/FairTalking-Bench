import os
from os.path import join
import argparse

DATASET_PATHS = {
    'original': "##path_for_ffpp##/c23/original_sequences/youtube/",
    'actors': "##path_for_ffpp##/c23/original_sequences/actors/",
    'Deepfakes': '##path_for_ffpp##/c23/manipulated_sequences/Deepfakes/',
    'Face2Face': '##path_for_ffpp##/c23/manipulated_sequences/Face2Face/',
    'FaceSwap': '##path_for_ffpp##/c23/manipulated_sequences/FaceSwap/',
    'FaceShifter': "##path_for_ffpp##/c23/manipulated_sequences/FaceShifter/",
    "NeuralTextures": "##path_for_ffpp##/c23/manipulated_sequences/NeuralTextures/"
}


def regenerate_video_level_txt(output_txt_path, compression='c23', max_frames=300):
    with open(output_txt_path, 'w') as txt_file:
        txt_file.write("# absolute_video_folder_path start_frame end_frame label\n")

        for dataset, dataset_root in DATASET_PATHS.items():
            images_root = join(dataset_root, compression, 'images')

            if not os.path.exists(images_root):
                print(f"⚠️ 跳过 {dataset}：找不到 {images_root}")
                continue

            label = 0 if dataset in ['original', 'actors'] else 1

            video_folders = sorted(os.listdir(images_root))

            for video_folder in video_folders:
                video_path = join(images_root, video_folder)

                if not os.path.isdir(video_path):
                    continue

                frame_files = sorted([
                    f for f in os.listdir(video_path)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                ])

                total_frames = len(frame_files)
                if total_frames == 0:
                    continue

                end_frame = min(total_frames, max_frames)
                abs_video_folder_path = os.path.abspath(video_path)

                txt_file.write(f"{abs_video_folder_path} 1 {end_frame} {label}\n")

                print(f"已添加: {abs_video_folder_path} 1 {end_frame} {label}")

    print(f"\n✅ 已生成 {output_txt_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_txt', type=str, default='train_video_level.txt', help='Output txt file path')
    parser.add_argument('--compression', type=str, default='c23', help='Compression level (c0/c23/c40)')
    parser.add_argument('--max_frames', type=int, default=300, help='Max frames per video (default 300)')
    args = parser.parse_args()

    regenerate_video_level_txt(args.output_txt, args.compression, args.max_frames)
