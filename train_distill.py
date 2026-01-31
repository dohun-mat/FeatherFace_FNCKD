from __future__ import print_function
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import argparse
import torch.utils.data as data
from data import WiderFaceDetection, detection_collate, preproc, cfg_mnet, cfg_re50
from layers.modules import MultiBoxLoss
from layers.functions.prior_box import PriorBox
import time
import datetime
import math
from models.retinaface import FeatherFace_resnet50, FeatherFace_mobilenet
import numpy as np
from thop import profile
from thop import clever_format

from distill import compute_kd_from_features, KDConfig
from itertools import chain # 상단에 추가

class FeatureExtractor:
    """
    훅(hook)을 사용하여 모델의 중간 레이어 출력을 추출하는 클래스.

    Args:
        model (nn.Module): 피쳐를 추출할 모델.
        layers_to_extract (list): 피쳐를 추출할 레이어의 이름 리스트.
                                  (예: ['backbone.bifpn', 'neck.layer2'])
    """
    def __init__(self, model: nn.Module, layers_to_extract: list):
        self.model = model
        self.layers_to_extract = layers_to_extract
        self.features = {}  # 추출된 피쳐를 저장할 딕셔너리
        self._hooks = []    # 등록된 훅을 관리하기 위한 리스트

        # model.named_modules()를 통해 전체 모듈을 순회하며
        # 원하는 레이어 이름과 일치하면 훅을 등록합니다.
        for name, module in self.model.named_modules():
            if name in self.layers_to_extract:
                # register_forward_hook는 forward 연산이 끝난 직후 실행될 함수를 등록합니다.
                hook_fn = self._create_hook(name)
                hook = module.register_forward_hook(hook_fn)
                self._hooks.append(hook)

    def _create_hook(self, name: str):
        # 클로저(closure)를 이용해 각 훅이 자신의 레이어 이름을 기억하도록 합니다.
        def hook(module, input, output):
            # forward 연산의 출력(output)을 self.features 딕셔너리에 저장
            self.features[name] = output
        return hook

    def remove_hooks(self):
        """등록된 모든 훅을 제거하여 메모리 누수를 방지합니다."""
        for hook in self._hooks:
            hook.remove()
        # print("All hooks removed.")

parser = argparse.ArgumentParser(description='Retinaface Training')
parser.add_argument('--training_dataset', default='./data/widerface/train/label.txt', help='Training dataset directory')
parser.add_argument('--network', default='mobile0.25', help='Backbone network mobile0.25 or resnet50')
parser.add_argument('--num_workers', default=4, type=int, help='Number of workers used in dataloading')
parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
parser.add_argument('--resume_net', default=None, help='resume net for retraining')
parser.add_argument('--resume_epoch', default=0, type=int, help='resume iter for retraining')
parser.add_argument('--weight_decay', default=5e-4, type=float, help='Weight decay for SGD')
parser.add_argument('--gamma', default=0.1, type=float, help='Gamma update for SGD')
parser.add_argument('--save_folder', default='./weights/', help='Location to save checkpoint models')
parser.add_argument('--trained_teacher_model', default='./weights/resnet50_Final.pth',
                    type=str, help='Trained state_dict file path to open')

args = parser.parse_args()

def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    print('Missing keys:{}'.format(len(missing_keys)))
    print('Unused checkpoint keys:{}'.format(len(unused_pretrained_keys)))
    print('Used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
    return True


def remove_prefix(state_dict, prefix):
    ''' Old style model is stored with all names of parameters sharing common prefix 'module.' '''
    print('remove prefix \'{}\''.format(prefix))
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}


def load_model(model, pretrained_path, load_to_cpu):
    print('Loading pretrained model from {}'.format(pretrained_path))
    if load_to_cpu:
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
    else:
        device = torch.cuda.current_device()
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage.cuda(device))
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model

def calculate_flops(net,img_dim):
    dummy_input = torch.randn(1, 3, img_dim, img_dim)
    
    macs, params = profile(net, inputs=(dummy_input,))
    macs, params = clever_format([macs, params], "%.3f")
    
    print('========================')
    print(f'Computational complexity: {macs}')
    print(f'Number of parameters: {params}')
    print('========================')
    return macs, params

if not os.path.exists(args.save_folder):
    os.mkdir(args.save_folder)
cfg = None
if args.network == "mobile0.25":
    cfg = cfg_mnet
elif args.network == "resnet50":
    cfg = cfg_re50


rgb_mean = (104, 117, 123) # bgr order
num_classes = 2
img_dim = cfg['image_size']
num_gpu = cfg['ngpu']
batch_size = cfg['batch_size']
max_epoch = cfg['epoch']
gpu_train = cfg['gpu_train']

num_workers = args.num_workers
momentum = args.momentum
weight_decay = args.weight_decay
initial_lr = cfg['lr']
gamma = args.gamma
training_dataset = args.training_dataset
save_folder = args.save_folder

teacher_model = FeatherFace_resnet50(cfg=cfg_re50)
student_model = FeatherFace_mobilenet(cfg=cfg)
# ==================== ✅ 여기에 어댑터 정의 코드 추가! ====================
print("Defining adapter layers for Knowledge Distillation...")

# 채널 정보 정의
student_backbone_c = [64, 128, 256]
teacher_backbone_c = [512, 1024, 2048]
student_neck_c = [64, 64, 64]
teacher_neck_c = [256, 256, 256]
# 
# 어댑터들을 담을 딕셔너리 생성
adapters = nn.ModuleDict({
    'backbone': nn.ModuleList([
        nn.Conv2d(s_chan, t_chan, kernel_size=1)
        for s_chan, t_chan in zip(student_backbone_c, teacher_backbone_c)
    ]),
    'backbone_cbam': nn.ModuleList([
        nn.Conv2d(s_chan, t_chan, kernel_size=1)
        for s_chan, t_chan in zip(student_backbone_c, teacher_backbone_c)
    ]),
    'bifpn': nn.ModuleList([
        nn.Conv2d(s_chan, t_chan, kernel_size=1)
        for s_chan, t_chan in zip(student_neck_c, teacher_neck_c)
    ]),
    'bifpn_cbam': nn.ModuleList([
        nn.Conv2d(s_chan, t_chan, kernel_size=1)
        for s_chan, t_chan in zip(student_neck_c, teacher_neck_c)
    ]),
    'ssh': nn.ModuleList([
        nn.Conv2d(s_chan, t_chan, kernel_size=1)
        for s_chan, t_chan in zip(student_neck_c, teacher_neck_c)
    ]),

    'ssh_cs': nn.ModuleList([
        nn.Conv2d(s_chan, t_chan, kernel_size=1)
        for s_chan, t_chan in zip(student_neck_c, teacher_neck_c)
    ])
})
print("Printing net...")
# calculate_flops(net, img_dim)

if args.resume_net is not None:
    print('Loading resume network...')
    state_dict = torch.load(args.resume_net)
    # create new OrderedDict that does not contain `module.`
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        head = k[:7]
        if head == 'module.':
            name = k[7:] # remove `module.`
        else:
            name = k
        new_state_dict[name] = v
    student_model.load_state_dict(new_state_dict)


teacher_model = load_model(teacher_model, args.trained_teacher_model, False)


print("Freezing teacher model weights...")
teacher_model.eval()  # 평가 모드로 설정
for param in teacher_model.parameters():
    param.requires_grad = False

if num_gpu > 1 and gpu_train:
    student_model = torch.nn.DataParallel(student_model).cuda()
    teacher_model = torch.nn.DataParallel(teacher_model).cuda()
    adapters  = torch.nn.DataParallel(adapters).cuda()
else:
    student_model = student_model.cuda()
    teacher_model = teacher_model.cuda()
    adapters = adapters.cuda()

cudnn.benchmark = True
params_to_train = chain(student_model.parameters(), adapters.parameters())
if cfg['optim'] == 'adamw':
    optimizer = torch.optim.AdamW(params_to_train, cfg['lr'])
# else:
#     optimizer = optim.SGD(student_model.parameters(), lr=initial_lr, momentum=momentum, weight_decay=weight_decay)

scheduler_data = WiderFaceDetection(training_dataset,preproc(img_dim, rgb_mean))
scheduler_dataloader = data.DataLoader(scheduler_data, batch_size, shuffle=True, num_workers=num_workers, collate_fn=detection_collate) 

scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=initial_lr, steps_per_epoch=len(scheduler_dataloader), epochs = max_epoch)

criterion = MultiBoxLoss(num_classes, 0.35, True, 0, True, 7, 0.35, False)

priorbox = PriorBox(cfg, image_size=(img_dim, img_dim))

# print("--- Teacher Model Modules ---")
# for name, _ in teacher_model.named_modules():
#     print(name)

with torch.no_grad():
    priors = priorbox.forward()
    priors = priors.cuda()

def train():
    
    student_model.train()
    epoch = 0 + args.resume_epoch
    print('Loading Dataset...')

    dataset = WiderFaceDetection(training_dataset,preproc(img_dim, rgb_mean))

    epoch_size = math.ceil(len(dataset) / batch_size)
    max_iter = max_epoch * epoch_size

    stepvalues = (cfg['decay1'] * epoch_size, cfg['decay2'] * epoch_size)
    step_index = 0

    if args.resume_epoch > 0:
        start_iter = args.resume_epoch * epoch_size
    else:
        start_iter = 0

    for iteration in range(start_iter, max_iter):
        if iteration % epoch_size == 0:
            # create batch iterator

            batch_iterator = iter(data.DataLoader(dataset, batch_size, shuffle=True, num_workers=num_workers, collate_fn=detection_collate))
            if (epoch % 10 == 0 and epoch > 0) or (epoch % 5 == 0 and epoch > cfg['decay1']):
                torch.save(student_model.state_dict(), save_folder + cfg['name']+ '_epoch_' + str(epoch) + '.pth')
            epoch += 1

        load_t0 = time.time() 
        if iteration in stepvalues:
            step_index += 1

        # load train data
        images, targets = next(batch_iterator)
        images = images.cuda()
        targets = [anno.cuda() for anno in targets]

        # 🛠️ CrossKD를 위한 교사 헤드 추출
        # teacher_model은 FeatherFace_resnet50 클래스의 인스턴스이며,
        # 이 클래스 내부에 BboxHead, ClassHead, LandmarkHead 모듈이 존재합니다.
        # 이 모듈들은 nn.ModuleList로 구성되어 있습니다.
        
        teacher_heads = nn.ModuleDict({
            't_b_c_0': teacher_model.backbone_0_cbam,
            't_b_c_1': teacher_model.backbone_1_cbam,
            't_b_c_2': teacher_model.backbone_2_cbam,
            't_bif': teacher_model.bifpn,
            't_bif_c_0': teacher_model.bif_cbam_0,
            't_bif_c_1': teacher_model.bif_cbam_1,
            't_bif_c_2': teacher_model.bif_cbam_2,
            't_ssh': nn.ModuleList([
                teacher_model.ssh1,
                teacher_model.ssh2,
                teacher_model.ssh3
            ]),
            'bbox': teacher_model.BboxHead,
            'cls': teacher_model.ClassHead,
            'lmk': teacher_model.LandmarkHead
        })
    
        layers_to_extract = ['body', 'backbone_0_cbam', 'backbone_1_cbam', 'backbone_2_cbam', 'bifpn', 'bif_cbam_0', 'bif_cbam_1', 'bif_cbam_2','ssh1', 'ssh2', 'ssh3', 'ssh1_cs', 'ssh2_cs', 'ssh3_cs', 'ClassHead.0', 'ClassHead.1', 'ClassHead.2', 'BboxHead.0', 'BboxHead.1', 'BboxHead.2', 'LandmarkHead.0', 'LandmarkHead.1', 'LandmarkHead.2']


        # ✅ 2. FeatureExtractor 객체 생성
        # 이 시점에 'bifpn' 레이어에 훅이 자동으로 등록됩니다.
        student_extractor = FeatureExtractor(model=student_model, layers_to_extract=layers_to_extract)
        teacher_extractor = FeatureExtractor(model=teacher_model, layers_to_extract=layers_to_extract)
        
        s_out = student_model(images)
        with torch.no_grad():
            t_out = teacher_model(images)
        

        # 학생과 교사 모델의 feature들을 담을 딕셔너리 생성
        student_features = {}
        teacher_features = {}

        # 각 딕셔너리에 추출된 feature들을 체계적으로 저장
        student_features['backbone'] = list(student_extractor.features['body'].values())
        teacher_features['backbone'] = list(teacher_extractor.features['body'].values())

        student_features['backbone_cbam'] = [student_extractor.features[f'backbone_{i}_cbam'] for i in range(3)]
        teacher_features['backbone_cbam'] = [teacher_extractor.features[f'backbone_{i}_cbam'] for i in range(3)]

        student_features['bifpn'] = student_extractor.features['bifpn']
        teacher_features['bifpn'] = teacher_extractor.features['bifpn']

        student_features['bifpn_cbam'] = [student_extractor.features[f'bif_cbam_{i}'] for i in range(3)]
        teacher_features['bifpn_cbam'] = [teacher_extractor.features[f'bif_cbam_{i}'] for i in range(3)]

        student_features['ssh'] = [student_extractor.features[f'ssh{i+1}'] for i in range(3)]
        teacher_features['ssh'] = [teacher_extractor.features[f'ssh{i+1}'] for i in range(3)]

        student_features['ssh_cs'] = [student_extractor.features[f'ssh{i+1}_cs'] for i in range(3)]
        teacher_features['ssh_cs'] = [teacher_extractor.features[f'ssh{i+1}_cs'] for i in range(3)]



        student_features['classhead'] = [student_extractor.features[f'ClassHead.{i}'] for i in range(3)]
        teacher_features['classhead'] = [teacher_extractor.features[f'ClassHead.{i}'] for i in range(3)]

        student_features['bboxhead'] = [student_extractor.features[f'BboxHead.{i}'] for i in range(3)]
        teacher_features['bboxhead'] = [teacher_extractor.features[f'BboxHead.{i}'] for i in range(3)]

        student_features['landmarkhead'] = [student_extractor.features[f'LandmarkHead.{i}'] for i in range(3)]
        teacher_features['landmarkhead'] = [teacher_extractor.features[f'LandmarkHead.{i}'] for i in range(3)]


        # # print(f"Original output shape: {output.shape}")
        # print(f"Extracted 'bifpn' feature map shape: {teacher_bifpn_feature_map[0].device}")
        # print(f"Extracted 'classHead' feature map shape: {teacher_classhead_feature_maps[0].device}")
        # print(f"Extracted 'bifpn' feature map shape: {teacher_bifpn_feature_map[1].shape}")
        # print(f"Extracted 'bifpn' feature map shape: {teacher_bifpn_feature_map[2].shape}")
        teacher_extractor.remove_hooks()
        student_extractor.remove_hooks()

##############################################################333
        kd_config = KDConfig(
            distill_cls_weight = 2,
            distill_bbox_weight = 1,
            distill_lmk_weight = 1,
            distill_weight = 0.0003,
            distill_bifpn_weight = 1,
            distill_ssh_weight = 1
        )
        
        distill_loss = compute_kd_from_features(s_out = student_features, t_out = teacher_features, kd_cfg = kd_config, adapters=adapters, teacher_heads = teacher_heads)
        
        # backprop
        optimizer.zero_grad()
        loss_l, loss_c, loss_landm = criterion(s_out, priors, targets)
        loss = distill_loss + cfg['loc_weight'] * loss_l + loss_c + loss_landm
        loss.backward()
        optimizer.step()
        scheduler.step()

        load_t1 = time.time()
        batch_time = load_t1 - load_t0
        eta = int(batch_time * (max_iter - iteration))
        lr = optimizer.param_groups[0]['lr']
        print('Epoch:{}/{} || Epochiter: {}/{} || Iter: {}/{} || Loc: {:.4f} Cla: {:.4f} Landm: {:.4f} Distill:{:.4f} || LR: {:.8f} || Batchtime: {:.4f} s || ETA: {}'
              .format(epoch, max_epoch, (iteration % epoch_size) + 1,
              epoch_size, iteration + 1, max_iter, loss_l.item(), loss_c.item(), loss_landm.item(), distill_loss.item(),lr, batch_time, str(datetime.timedelta(seconds=eta))))
          
    torch.save(student_model.state_dict(), save_folder + cfg['name'] + '_Final.pth')

if __name__ == '__main__':
    train()