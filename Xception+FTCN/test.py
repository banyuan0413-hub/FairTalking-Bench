"""
eval pretained model.
"""
import os
import numpy as np
from os.path import join
import cv2
import random
import datetime
import time
import yaml
import pickle
from tqdm import tqdm
from copy import deepcopy
from PIL import Image as pil_image
from metrics.utils import get_test_metrics
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.utils.data
import torch.optim as optim

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from dataset.ff_blend import FFBlendDataset
from dataset.fwa_blend import FWABlendDataset
from dataset.pair_dataset import pairDataset

from trainer.trainer import Trainer
from detectors import DETECTOR
from metrics.base_metrics_class import Recorder
from collections import defaultdict
import os
print("Current working directory:", os.getcwd())

import argparse
from logger import create_logger

parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str, 
                    default='./training/config/detector/xception.yaml',
                    help='path to detector YAML file')
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--weights_path', type=str, 
                    default='./checkpoints/ckpt_best.pth')
parser.add_argument('--dataset_json_folder', type=str, default=None,
                    help='override dataset JSON folder')
parser.add_argument('--save_path', type=str, default=None,
                    help='path to save video-level predictions CSV')
parser.add_argument('--metrics_path', type=str, default=None,
                    help='path to save metrics JSON')
#parser.add_argument("--lmdb", action='store_true', default=False)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config):
    def get_test_data_loader(config, test_name):
        # update the config dictionary with the specific testing dataset
        config = config.copy()  # create a copy of config to avoid altering the original one
        config['test_dataset'] = test_name  # specify the current test dataset
        test_set = DeepfakeAbstractBaseDataset(
                config=config,
                mode='test', 
            )
        test_data_loader = \
            torch.utils.data.DataLoader(
                dataset=test_set, 
                batch_size=config['test_batchSize'],
                shuffle=False, 
                # num_workers=int(config['workers']),
                num_workers=0,
                collate_fn=test_set.collate_fn,
                drop_last=False
            )
        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


def choose_metric(config):
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


def test_one_dataset(model, data_loader, collect_feat=False, feat_out_dir=None):
    prob_list = []
    label_list = []

    if collect_feat and feat_out_dir:
        os.makedirs(feat_out_dir, exist_ok=True)

    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        data, label, mask, landmark = data_dict['image'], data_dict['label'], data_dict['mask'], data_dict['landmark']
        label = torch.where(data_dict['label'] != 0, 1, 0)
        data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
        if mask is not None:     data_dict['mask'] = mask.to(device)
        if landmark is not None: data_dict['landmark'] = landmark.to(device)

        out = inference(model, data_dict)
        probs  = out['prob'].detach().cpu().numpy().ravel()
        labels = data_dict['label'].detach().cpu().numpy().ravel()

        prob_list.append(probs)
        label_list.append(labels)

        # 如需特征，立刻落盘分片，不入内存
        if collect_feat and ('feat' in out):
            feat_np = out['feat'].detach().cpu().numpy()
            np.save(os.path.join(feat_out_dir, f"feat_batch_{i:06d}.npy"), feat_np)

        # 及时释放
        del out, probs, labels, data_dict
        torch.cuda.empty_cache()

    probs_all  = np.concatenate(prob_list,  axis=0)
    labels_all = np.concatenate(label_list, axis=0)
    return probs_all, labels_all






  
def test_epoch(model, test_data_loaders):
    # set model to eval mode
    model.eval()

    # define test recorder
    metrics_all_datasets = {}

    # testing for all test data
    keys = test_data_loaders.keys()
    for key in keys:
        data_dict = test_data_loaders[key].dataset.data_dict
        # compute loss for each dataset
        predictions_nps, label_nps= test_one_dataset(model, test_data_loaders[key])
        
        # compute metric for each dataset
        metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps,
                                              img_names=data_dict['image'])
        metrics_all_datasets[key] = metric_one_dataset
        
        # info for each dataset
        tqdm.write(f"dataset: {key}")
        for k, v in metric_one_dataset.items():
            tqdm.write(f"{k}: {v}")

    return metrics_all_datasets

@torch.no_grad()
def inference(model, data_dict):
    predictions = model(data_dict, inference=True)
    return predictions

import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
import json
def main():
    # parse options and load config
    with open(args.detector_path, 'r') as f:
        detector_config = yaml.safe_load(f)
    with open('./training/config/test_config.yaml', 'r') as f:
        test_config = yaml.safe_load(f)
    if 'label_dict' in detector_config:
        test_config['label_dict'] = detector_config['label_dict']
    detector_config.update(test_config)
    config = detector_config
    weights_path = None

    # If arguments are provided, they will overwrite the yaml settings
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.dataset_json_folder:
        config['dataset_json_folder'] = args.dataset_json_folder
    if args.weights_path:
        config['weights_path'] = args.weights_path
        weights_path = args.weights_path
    
    # init seed
    init_seed(config)

    # set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)
    
    # prepare the model (detector)
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    epoch = 0
    if weights_path:
        try:
            epoch = int(weights_path.split('/')[-1].split('.')[0].split('_')[2])
        except:
            epoch = 0
        ckpt = torch.load(weights_path, map_location=device)
        
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            ckpt = ckpt['state_dict']

        # 去掉 "module." 前缀
        new_ckpt = {}
        for k, v in ckpt.items():
            if k.startswith('module.'):
                new_k = k[len('module.'):]
            else:
                new_k = k
            new_ckpt[new_k] = v

        model.load_state_dict(new_ckpt, strict=True)
        print('===> Load checkpoint done!')
    else:
        print('Fail to load the pre-trained weights')
    
    model.eval()
    all_frame_records = []

    for key, loader in test_data_loaders.items():
        print(f"Processing dataset: {key}")
        data_dict = loader.dataset.data_dict
        predictions_nps, label_nps = test_one_dataset(model, loader)

        video_names = []
        for sample_imgs in data_dict['image']:
            if isinstance(sample_imgs, (list, tuple)):
                p = sample_imgs[0] if sample_imgs else None
            else:
                p = sample_imgs
            video_names.append(os.path.basename(os.path.dirname(p)) if p else "unknown_video")

        if len(video_names) != len(predictions_nps):
            raise ValueError(
                f"Number of image paths ({len(video_names)}) does not match "
                f"number of predictions ({len(predictions_nps)}) for dataset {key}."
            )

        for video_name, gt, prob in zip(video_names, label_nps, predictions_nps):
            all_frame_records.append({
                "video_path": video_name,
                "label": int(gt),
                "fake_probability": float(prob),
            })

    if not all_frame_records:
        raise RuntimeError("No predictions were collected. Please check test_dataset and data paths.")

    print("Aggregating frame-level results to video-level...")
    df_frames = pd.DataFrame(all_frame_records)
    df_videos = (
        df_frames.groupby('video_path')
        .agg(fake_probability=('fake_probability', 'mean'), label=('label', 'first'))
        .reset_index()
    )
    df_videos['prediction'] = (df_videos['fake_probability'] >= 0.5).astype(int)
    df_videos = df_videos[['video_path', 'label', 'prediction', 'fake_probability']]

    default_dataset_name = args.test_dataset[0] if args.test_dataset else config['test_dataset'][0]
    save_path = args.save_path or (
        f"./training/result_imbalanced/real-ablation/"
        f"Predict_{default_dataset_name}x3.csv"
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_videos.to_csv(save_path, index=False)

    print(f"Video-level CSV saved to: {save_path}")
    print("Aggregated results preview:")
    print(df_videos.head())

    try:
        y_true = df_videos['label'].values
        y_pred_prob = df_videos['fake_probability'].values
        y_pred = df_videos['prediction'].values

        auc = roc_auc_score(y_true, y_pred_prob)
        acc = accuracy_score(y_true, y_pred)

        print("\n===== Evaluation Metrics =====")
        print(f"AUC: {auc:.4f}")
        print(f"ACC: {acc:.4f}")
        print("================================")
        if args.metrics_path:
            os.makedirs(os.path.dirname(args.metrics_path), exist_ok=True)
            with open(args.metrics_path, 'w') as f:
                json.dump({"auc": float(auc), "acc": float(acc), "num_videos": int(len(df_videos))}, f, indent=2)
            print(f"Metrics JSON saved to: {args.metrics_path}")
    except Exception as e:
        print("Failed to compute AUC/ACC:", e)

    print('===> Test Done!')


if __name__ == '__main__':
    main()
