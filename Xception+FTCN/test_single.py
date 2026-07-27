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
def main():
    # parse options and load config
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)
    with open('./training/config/test_config.yaml', 'r') as f:
        config2 = yaml.safe_load(f)
    config.update(config2)
    if 'label_dict' in config:
        config2['label_dict']=config['label_dict']
    weights_path = None

    # If arguments are provided, they will overwrite the yaml settings
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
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
        
        if 'state_dict' in ckpt:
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
    
    # ====== 模型测试 ======
    model.eval()
    
    all_frame_records = [] # 更改变量名以明确这是帧级别的记录

    for key, loader in test_data_loaders.items():
        print(f"Processing dataset: {key}")
        data_dict = loader.dataset.data_dict
        predictions_nps, label_nps= test_one_dataset(model, loader)

        # 依旧是从每一帧的路径中获取视频名
        # video_names = [os.path.basename(os.path.dirname(p)) for p in data_dict['image']]
        video_names = []

        for sample_imgs in data_dict['image']:
            # 如果是一个视频/clip 的多帧（list/tuple），就取第一帧的路径
            if isinstance(sample_imgs, (list, tuple)):
                if len(sample_imgs) == 0:
                    video_names.append("unknown_video")
                    continue
                p = sample_imgs[0]
            else:
                # 如果本身就是单帧字符串路径
                p = sample_imgs

            video_names.append(os.path.basename(os.path.dirname(p)))
        # 这里的 pred_labels 是基于单帧的，我们可以暂时忽略
        # pred_labels = (predictions_nps >= 0.5).astype(int) 

        # 首先，收集所有【帧】的记录
        for video_name, gt, prob in zip(video_names, label_nps, predictions_nps):
            all_frame_records.append({
                "video_path": video_name,
                "label": int(gt),                # Ground truth (对于一个视频所有帧来说应该是相同的)
                "fake_probability": float(prob)  # 单帧的预测概率
            })

    # ====== 聚合结果为视频级别 ======
    print("Aggregating frame-level results to video-level...")
    
    # 1. 将所有帧的记录转换为DataFrame
    df_frames = pd.DataFrame(all_frame_records)

    # 2. 按 video_path 分组，并计算每个视频的平均概率
    #    我们假设一个视频的所有帧的label都是一样的，所以取第一个即可 ('first')
    aggregation_logic = {
        'fake_probability': 'mean',
        'label': 'first'
    }
    df_videos = df_frames.groupby('video_path').agg(aggregation_logic).reset_index()

    # 3. 基于聚合后的平均概率，生成视频的最终预测标签
    df_videos['prediction'] = (df_videos['fake_probability'] >= 0.5).astype(int)
    
    # 4. 调整列的顺序，使其更清晰
    df_videos = df_videos[['video_path', 'label', 'prediction', 'fake_probability']]


    # ====== 保存结果为 CSV ======
    train_name = os.path.basename(os.path.dirname(weights_path))  # 训练集名字（如 Sonic）
    test_name  = "_".join(config["test_dataset"])                 # 测试集名字（如 AniPortrait）
    save_dir   = "./training/result_FTCN/single_method"
    os.makedirs(save_dir, exist_ok=True)
    save_path  = os.path.join(save_dir, f"{train_name}_Predict_{test_name}.csv")

    df_videos.to_csv(save_path, index=False)
    print(f"✅ CSV saved to: {save_path}")
    # save_path = f"./training/results/{args.test_dataset[0]}/Predict_{args.test_dataset[0]}.csv"
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # df_videos.to_csv(save_path, index=False)
    
    print(f"Video-level CSV saved to: {save_path}")
    print("Aggregated results preview:")
    
    print(df_videos.head())


      # ====== 🎯 计算 AUC 和 ACC ======
    try:
        y_true = df_videos['label'].values
        y_pred_prob = df_videos['fake_probability'].values
        y_pred = df_videos['prediction'].values

        auc = roc_auc_score(y_true, y_pred_prob)
        acc = accuracy_score(y_true, y_pred)

        print("\n📊 ===== Evaluation Metrics =====")
        print(f"AUC: {auc:.4f}")
        print(f"ACC: {acc:.4f}")
        print("================================")
    except Exception as e:
        print("⚠️ 计算 AUC/ACC 时出错:", e)

    print('===> Test Done!')


    # all_records = []

    # for key, loader in test_data_loaders.items():
    #     print(f"Processing dataset: {key}")
    #     data_dict = loader.dataset.data_dict
    #     predictions_nps, label_nps= test_one_dataset(model, loader)

    #     img_names = [os.path.basename(os.path.dirname(p)) for p in data_dict['image']]

    #     # 0.5 作为阈值划分真假
    #     pred_labels = (predictions_nps >= 0.5).astype(int)

    #     for video_name, gt, pred, prob in zip(img_names, label_nps, pred_labels, predictions_nps):
    #         all_records.append({
    #             "video_path": video_name,
    #             "label": int(gt),                # ground truth
    #             "prediction": int(pred),         # 模型预测0/1
    #             "fake_probability": float(prob)  # 概率
    #         })

    # # ====== 保存结果为 CSV ======
    # save_path = "./training/reslut/Predict_DeepDiffusion.csv"
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # df = pd.DataFrame(all_records)
    # df.to_csv(save_path, index=False)
    # print(f"CSV saved to: {save_path}")
    # print(df.head())

    # print('===> Test Done!')


if __name__ == '__main__':
    main()
