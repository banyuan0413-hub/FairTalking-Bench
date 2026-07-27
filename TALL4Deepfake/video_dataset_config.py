

DATASET_CONFIG = {
    'ffpp': {
        'num_classes': 2,
        'train_list_name': 'train_split.txt',
        'val_list_name': 'val_split.txt',
        'test_list_name': 'test_split.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },
    'DeepDiffusion':
        {'num_classes': 2,
        'train_list_name': 'train.txt',
        'val_list_name': 'val.txt',
        'test_list_name': 'test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'AniPortrait':
        {'num_classes': 2,
        'train_list_name': 'AniPortrait_train.txt',
        'test_list_name': 'AniPortrait_test.txt',
        'val_list_name': 'AniPortrait_val.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
    
    'Ditto':
        {'num_classes': 2,
        'train_list_name': 'Ditto_train.txt',
        'test_list_name': 'Ditto_test.txt',
        'val_list_name': 'Ditto_val.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'EDTalk':
        {'num_classes': 2,
        'train_list_name': 'EDTalk_train.txt',
        'test_list_name': 'EDTalk_test.txt',
        # 'test_list_name': 'EDTalk_val.txt',
        'val_list_name':'EDTalk_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'Float':
        {'num_classes': 2,
        'train_list_name': 'Float_train.txt',
        'test_list_name': 'Float_test.txt',
        'val_list_name': 'Float_val.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'Hallo':
        {'num_classes': 2,
        'train_list_name': 'Hallo_train.txt',
        'test_list_name': 'Hallo_test.txt',
        'val_list_name': 'Hallo_val.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
    
    'JoyVASA':
        {'num_classes': 2,
        'train_list_name': 'JoyVASA_train.txt',
        'test_list_name': 'JoyVASA_test.txt',
        'val_list_name': 'JoyVASA_val.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'SadTalk':
        {'num_classes': 2,
        'train_list_name': 'SadTalk_train.txt',
        'test_list_name': 'SadTalk_test.txt',
        'val_list_name': 'SadTalk_val.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'Sonic':
        {'num_classes': 2,
        'train_list_name': 'Sonic_train.txt',
        'test_list_name': 'Sonic_test.txt',
        # 'test_list_name': 'Sonic_val.txt',
        'val_list_name': 'Sonic_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'imbalanced945':
        {'num_classes': 2,
        'train_list_name': 'imbalanced945.txt',
        'val_list_name': 'val.txt',
        'test_list_name': 'test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'imbalanced2249':
        {'num_classes': 2,
        'train_list_name': 'imbalanced2249.txt',
        'val_list_name': 'val.txt',
        'test_list_name': 'test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
     'imbalanced4743':
        {'num_classes': 2,
        'train_list_name': 'imbalanced4743.txt',
        'val_list_name': 'val.txt',
        'test_list_name': 'test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
    
    'imbalanced1489':
        {'num_classes': 2,
        'train_list_name': 'imbalanced1489.txt',
        'val_list_name': 'val.txt',
        'test_list_name': 'test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
        
    'imbalanced1150':
        {'num_classes': 2,
        'train_list_name': 'imbalanced1150.txt',
        'val_list_name': 'val.txt',
        'test_list_name': 'test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,},
    
    # === 8 个单生成器子集配置 ===
    'single_AniPortrait': {
        'num_classes': 2,
        'train_list_name': 'single_AniPortrait_train.txt',
        'val_list_name': 'single_AniPortrait_val.txt',
        'test_list_name': 'single_AniPortrait_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_SadTalk': {
        'num_classes': 2,
        'train_list_name': 'single_SadTalk_train.txt',
        'val_list_name': 'single_SadTalk_val.txt',
        'test_list_name': 'single_SadTalk_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_Float': {
        'num_classes': 2,
        'train_list_name': 'single_Float_train.txt',
        'val_list_name': 'single_Float_val.txt',
        'test_list_name': 'single_Float_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_Hallo': {
        'num_classes': 2,
        'train_list_name': 'single_Hallo_train.txt',
        'val_list_name': 'single_Hallo_val.txt',
        'test_list_name': 'single_Hallo_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_JoyVASA': {
        'num_classes': 2,
        'train_list_name': 'single_JoyVASA_train.txt',
        'val_list_name': 'single_JoyVASA_val.txt',
        'test_list_name': 'single_JoyVASA_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_Ditto': {
        'num_classes': 2,
        'train_list_name': 'single_Ditto_train.txt',
        'val_list_name': 'single_Ditto_val.txt',
        'test_list_name': 'single_Ditto_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_EDTalk': {
        'num_classes': 2,
        'train_list_name': 'single_EDTalk_train.txt',
        'val_list_name': 'single_EDTalk_val.txt',
        'test_list_name': 'single_EDTalk_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },

    'single_Sonic': {
        'num_classes': 2,
        'train_list_name': 'single_Sonic_train.txt',
        'val_list_name': 'single_Sonic_val.txt',
        'test_list_name': 'single_Sonic_test.txt',
        'filename_seperator': " ",
        'image_tmpl': '{:06d}.png',
        'filter_video': 3,
    },


    'DeepDiffusion_video': {
        'num_classes': 2,
        'train_list_name': 'train_split.txt',
        'val_list_name': 'val_split.txt',
        'test_list_name': 'test_split.txt',
        'filename_seperator': " ",
        'image_tmpl': '',          # 视频模式不需要帧模板
        'filter_video': 1,         # 视频模式通常设为 0 或 1
},

        
}


def get_dataset_config(dataset, use_lmdb=False):
    ret = DATASET_CONFIG[dataset]
    num_classes = ret['num_classes']
    train_list_name = ret['train_list_name'].replace("txt", "lmdb") if use_lmdb \
        else ret['train_list_name']
    val_list_name = ret['val_list_name'].replace("txt", "lmdb") if use_lmdb \
        else ret['val_list_name']
    test_list_name = ret['test_list_name'].replace("txt", "lmdb") if use_lmdb \
        else ret['test_list_name']
    filename_seperator = ret['filename_seperator']
    image_tmpl = ret['image_tmpl']
    filter_video = ret.get('filter_video', 0)
    label_file = ret.get('label_file', None)

    return num_classes, train_list_name, val_list_name, test_list_name, filename_seperator, \
           image_tmpl, filter_video, label_file
