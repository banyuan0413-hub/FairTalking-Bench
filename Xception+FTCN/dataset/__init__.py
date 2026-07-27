import os
import sys
current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)


def _optional_import(module_name, attr_name):
    try:
        module = __import__(f'training.dataset.{module_name}', fromlist=[attr_name])
        return getattr(module, attr_name)
    except ModuleNotFoundError:
        return None


I2GDataset = _optional_import('I2G_dataset', 'I2GDataset')
IIDDataset = _optional_import('iid_dataset', 'IIDDataset')
DeepfakeAbstractBaseDataset = _optional_import('abstract_dataset', 'DeepfakeAbstractBaseDataset')
FFBlendDataset = _optional_import('ff_blend', 'FFBlendDataset')
FWABlendDataset = _optional_import('fwa_blend', 'FWABlendDataset')
LRLDataset = _optional_import('lrl_dataset', 'LRLDataset')
pairDataset = _optional_import('pair_dataset', 'pairDataset')
SBIDataset = _optional_import('sbi_dataset', 'SBIDataset')
LSDADataset = _optional_import('lsda_dataset', 'LSDADataset')
TALLDataset = _optional_import('tall_dataset', 'TALLDataset')
