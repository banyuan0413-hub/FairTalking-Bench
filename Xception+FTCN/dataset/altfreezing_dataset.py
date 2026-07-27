import os
import sys
import random
from typing import List, Tuple

import torch

current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from training.altfreezing_augmentation import AltFreezingVideoAugmentation


class AltFreezingDataset(DeepfakeAbstractBaseDataset):
    """
    DeepfakeBench dataset wrapper for AltFreezing.

    It keeps the same tuple interface as `DeepfakeAbstractBaseDataset`:
    `(image, label, landmark, mask)`.
    """

    def __init__(self, config, mode='train'):
        super().__init__(config, mode)

        aug_config = config.get('altfreezing', {}).get('video_augmentation', {})
        self.enable_augmentation = bool(
            mode == 'train'
            and self.video_level
            and aug_config.get('enable', False)
        )

        if self.enable_augmentation:
            self.video_augmentation = AltFreezingVideoAugmentation(
                temporal_dropout_prob=aug_config.get('temporal_dropout_prob', 0.3),
                temporal_repeat_prob=aug_config.get('temporal_repeat_prob', 0.3),
                clip_blending_prob=aug_config.get('clip_blending_prob', 0.3),
                max_dropout_frames=aug_config.get('max_dropout_frames', 3),
                max_repeat_frames=aug_config.get('max_repeat_frames', 3),
            )
            self.real_clip_pool: List[torch.Tensor] = []
            self.pool_size = aug_config.get('pool_size', 100)
            self.apply_prob = aug_config.get('apply_prob', 0.7)
        else:
            self.video_augmentation = None
            self.real_clip_pool = []
            self.pool_size = 0
            self.apply_prob = 0.0

    def _update_real_clip_pool(self, clip: torch.Tensor) -> None:
        if len(self.real_clip_pool) >= self.pool_size:
            remove_idx = random.randint(0, len(self.real_clip_pool) - 1)
            self.real_clip_pool.pop(remove_idx)
        self.real_clip_pool.append(clip.detach().clone())

    @staticmethod
    def _to_tchw(frames: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        if frames.dim() != 4:
            raise ValueError(f"Unexpected frame tensor shape: {tuple(frames.shape)}")

        if frames.shape[1] == 3:
            return frames, False  # already [T, C, H, W]
        if frames.shape[0] == 3:
            return frames.permute(1, 0, 2, 3), True  # [C, T, H, W] -> [T, C, H, W]

        raise ValueError(f"Unexpected frame tensor shape: {tuple(frames.shape)}")

    def __getitem__(self, index):
        image_tensors, label, landmark_tensors, mask_tensors = super().__getitem__(index)

        if not self.enable_augmentation:
            return image_tensors, label, landmark_tensors, mask_tensors

        frames_tchw, was_cthw = self._to_tchw(image_tensors)
        original_label = int(label)

        if original_label == 0:
            self._update_real_clip_pool(frames_tchw)
            if random.random() < self.apply_prob:
                augmented_frames, final_label = self.video_augmentation(
                    frames_tchw,
                    self.real_clip_pool if self.real_clip_pool else None,
                )
            else:
                augmented_frames, final_label = frames_tchw, original_label
        else:
            augmented_frames, final_label = frames_tchw, original_label

        if was_cthw:
            augmented_frames = augmented_frames.permute(1, 0, 2, 3)

        return augmented_frames, final_label, landmark_tensors, mask_tensors
