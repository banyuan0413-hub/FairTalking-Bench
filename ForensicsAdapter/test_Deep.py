"""
eval pretained model.
"""
import os
import csv
from datetime import datetime

import numpy as np
import random
import yaml
from tqdm import tqdm
from trainer.metrics.utils import get_test_metrics
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.utils.data
from pathlib import Path
import re
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from model.ds import DS

import argparse

parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str, 
                    default='./config/test.yaml',
                    help='path to detector YAML file')
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--weights_path', type=str,
                    #  ds_ _2024-12-20-21-48-57ds_ _2024-12-30-18-07-52
                    #ds_ _2024-12-22-15-55-57 FFIW 83 71  WDF auc: 0.8351 video_auc: 0.8747 DF10  video_auc: 0.98225  auc: 0.961988821
                    #ds_ _2024-12-26-16-47-41  WDF 85 86   DF10 0.95505  video_auc: 0.97841
                    default='./logs/ckpt_best.pth')  #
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
                num_workers=int(config['workers']),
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


def test_one_dataset(model, data_loader):
    prediction_lists = []
    #feature_lists = []
    label_lists = []
    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        if i == 0:
            x = data_dict['image']
            print("[DEBUG] batch image tensor:", x.shape, x.dtype, x.device)
            print("[DEBUG] batch labels (raw):", data_dict['label'][:8].tolist())
            print("[DEBUG] first 5 img_names:", data_loader.dataset.data_dict['image'][:5])

        # get data
        data, label, mask, landmark = \
        data_dict['image'], data_dict['label'], data_dict['mask'], data_dict['landmark']
        label = torch.where(data_dict['label'] != 0, 1, 0)
        # move data to GPU
        data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
        if mask is not None:
            data_dict['mask'] = mask.to(device)
        if landmark is not None:
            data_dict['landmark'] = landmark.to(device)

        # model forward without considering gradient computation
        predictions = inference(model, data_dict)
        label_lists += list(data_dict['label'].cpu().detach().numpy())
        prediction_lists += list(predictions['prob'].cpu().detach().numpy())
        #feature_lists += list(predictions['feat'].cpu().detach().numpy())
    
    return np.array(prediction_lists), np.array(label_lists)#,np.array(feature_lists)


def test_epoch(model, test_data_loaders, save_root=None, run_tag=""):
    """
    评测所有测试集，并把每个测试集的预测结果落盘为 CSV，
    文件名中包含该测试集的 AUC 和 ACC。
    同时输出一个汇总 CSV（summary.csv）。
    """
    model.eval()
    metrics_all_datasets = {}

    # 创建保存目录
    if save_root is None:
        save_root = "./test_results"
    os.makedirs(save_root, exist_ok=True)

    # 汇总表头
    summary_rows = [["dataset", "auc", "acc", "num_samples", "csv_path"]]

    for key in test_data_loaders.keys():
        data_dict = test_data_loaders[key].dataset.data_dict
        predictions_nps, label_nps = test_one_dataset(model, test_data_loaders[key])

        metric_one_dataset = get_test_metrics(
            y_pred=predictions_nps,
            y_true=label_nps,
            img_names=data_dict['image']
        )
        metrics_all_datasets[key] = metric_one_dataset

        # 打印指标
        tqdm.write(f"dataset: {key}")
        for k, v in metric_one_dataset.items():
            tqdm.write(f"{k}: {v}")

        # 取出 auc / acc（容错：没有就用 NaN）
        auc_val = float(metric_one_dataset.get("auc", float("nan")))
        acc_val = float(metric_one_dataset.get("acc", float("nan")))

        def fmt(x):
            return ("{:.4f}".format(x)) if (x == x) else "nan"  # NaN 自身不等于自身

        auc_str = fmt(auc_val)
        acc_str = fmt(acc_val)

        # 规整测试集名，避免非法文件名字符
        safe_key = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key))
        tag = f"_{run_tag}" if run_tag else ""

        # === 结果 CSV：文件名含 AUC/ACC ===
        fname = f"{safe_key}_auc{auc_str}_acc{acc_str}{tag}.csv"
        fpath = os.path.join(save_root, fname)

        # 写入：image, label, prob
        with open(fpath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "label", "prob"])
            # 注意：data_dict['image'] 与 label/pred 顺序应对应你的 DataLoader collate
            # 这里按 test_one_dataset 的返回顺序来写
            for img, y, p in zip(data_dict['image'], label_nps.tolist(), predictions_nps.tolist()):
                writer.writerow([img, y, p])

        # 汇总
        summary_rows.append([safe_key, auc_str, acc_str, len(label_nps), fpath])

    # 写一份汇总 CSV
    summary_path = os.path.join(save_root, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(summary_rows)

    tqdm.write(f"[SAVE] per-dataset CSV & summary saved to: {save_root}")
    return metrics_all_datasets


    
# def test_epoch(model, test_data_loaders):
#     # set model to eval mode
#     model.eval()

#     # define test recorder
#     metrics_all_datasets = {}

#     # testing for all test data
#     keys = test_data_loaders.keys()
#     for key in keys:
#         data_dict = test_data_loaders[key].dataset.data_dict
#         # compute loss for each dataset
#         predictions_nps, label_nps = test_one_dataset(model, test_data_loaders[key])
#         print(f'name {data_dict.keys()}')
#         # compute metric for each dataset
#         metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps,
#                                               img_names=data_dict['image'])
#         metrics_all_datasets[key] = metric_one_dataset
        
#         # info for each dataset
#         tqdm.write(f"dataset: {key}")
#         for k, v in metric_one_dataset.items():
#             tqdm.write(f"{k}: {v}")

#     return metrics_all_datasets

@torch.no_grad()
def inference(model, data_dict):
    predictions = model(data_dict, inference=True)
    return predictions


def main():
    # parse options and load config
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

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

    model = DS(clip_name=config['clip_model_name'],
               adapter_vit_name=config['vit_name'],
               num_quires=config['num_quires'],
               fusion_map=config['fusion_map'],
               mlp_dim=config['mlp_dim'],
               mlp_out_dim=config['mlp_out_dim'],
               head_num=config['head_num'],
               device=config['device'])
    epoch = 0
    #weights_paths = [
    #                 './logs/ds_ _2024-09-25-14-26-04/test/avg/ckpt_best.pth',
    #                ]



    stem = Path(weights_path).stem  # e.g., "ckpt_best"
    m = re.search(r'(\d+)', stem)
    epoch = int(m.group(1)) if m else -1

    # === 统一加载 + 测试 ===
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt, strict=False)
    model.to(device)
    print(f'===> Load {weights_path} done! (epoch={epoch})')

    # 设置保存目录：test_results/<时间>__<权重stem>/
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_tag = f"{stem}"  # 也可以附加 epoch 信息等
    save_root = os.path.join("./test_results", f"{timestamp}__{stem}")
    os.makedirs(save_root, exist_ok=True)

    # 传入 save_root 与 run_tag，文件名里会拼接 auc/acc
    best_metric = test_epoch(model, test_data_loaders, save_root=save_root, run_tag=run_tag)
    print('===> Test Done!')
    
    # try:
    #     stem = Path(weights_path).stem
    #     m = re.search(r'(\d+)', stem)
    #     epoch = int(m.group(1)) if m else -1
    # except Exception as e:
    #     print(f"[WARN] parse epoch failed: {e}")
    #     epoch = 0
    # else:
    #     # 无论是否匹配到数字，都该继续加载和测试
    #     ckpt = torch.load(weights_path, map_location=device)

    # # 加载与测试移到 try/except 后统一执行
    # model.load_state_dict(ckpt, strict=False)
    # model.to(device)
    # print(f'===> Load {weights_path} done! (epoch={epoch})')
    # best_metric = test_epoch(model, test_data_loaders)
    # print('===> Test Done!')

    # try:
    #     stem = Path(weights_path).stem  # e.g. "ckpt_best"
    #     m = re.search(r'(\d+)', stem)
    #     epoch = int(m.group(1)) if m else -1   # 或者 0
    #             # epoch = int(weights_path.split('/')[-1].split('.')[0].split('_')[2])
    # except:
    #     epoch = 0
    #     ckpt = torch.load(weights_path, map_location=device)
    #     model.load_state_dict(ckpt, strict=False)
    #     model.to(device)

    #     print(f'===> Load {weights_path} done!')

    #     # start testing
    #     best_metric = test_epoch(model, test_data_loaders)
    #     print('===> Test Done!')

if __name__ == '__main__':
    main()
