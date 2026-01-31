import torch
import torch.nn as nn
import torchvision.models.detection.backbone_utils as backbone_utils
import torchvision.models._utils as _utils
import torch.nn.functional as F
from collections import OrderedDict

from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter as _IntermediateLayerGetter

from models.net import MobileNetV1 as MobileNetV1
from models.net import SSH as SSH
from models.net import BiFPN as BiFPN
from models.net import CBAM as CBAM
from models.net import ChannelShuffle2 as ChannelShuffle


class ClassHead(nn.Module):
    def __init__(self,inchannels=512,num_anchors=3):
        super(ClassHead,self).__init__()
        self.num_anchors = num_anchors
        self.conv1x1 = nn.Conv2d(inchannels,self.num_anchors*2,kernel_size=(1,1),stride=1,padding=0)

    def forward(self,x):
        out = self.conv1x1(x)
        out = out.permute(0,2,3,1).contiguous()
        
        return out.view(out.shape[0], -1, 2)

class BboxHead(nn.Module):
    def __init__(self,inchannels=512,num_anchors=3):
        super(BboxHead,self).__init__()
        self.conv1x1 = nn.Conv2d(inchannels,num_anchors*4,kernel_size=(1,1),stride=1,padding=0)

    def forward(self,x):
        out = self.conv1x1(x)
        out = out.permute(0,2,3,1).contiguous()

        return out.view(out.shape[0], -1, 4)

class LandmarkHead(nn.Module):
    def __init__(self,inchannels=512,num_anchors=3):
        super(LandmarkHead,self).__init__()
        self.conv1x1 = nn.Conv2d(inchannels,num_anchors*10,kernel_size=(1,1),stride=1,padding=0)

    def forward(self,x):
        out = self.conv1x1(x)
        out = out.permute(0,2,3,1).contiguous()

        return out.view(out.shape[0], -1, 10)

class FeatherFace_mobilenet(nn.Module):
    def __init__(self, cfg = None, phase = 'train'):
        """
        :param cfg:  Network related settings.
        :param phase: train or test.
        """
        super(FeatherFace_mobilenet,self).__init__()

        self.cfg = cfg
        self.phase = phase
        backbone = None
        
        # if cfg['name'] == 'mobilenet0.25':
        backbone = MobileNetV1()
        if cfg['pretrain']:
            checkpoint = torch.load("./weights/mobilenetV1X0.25_pretrain.tar", map_location=torch.device('cpu'))
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in checkpoint['state_dict'].items():
                name = k[7:]  # remove module.
                new_state_dict[name] = v
            # load params
            backbone.load_state_dict(new_state_dict)

        self.body = _utils.IntermediateLayerGetter(backbone, cfg['return_layers'])

        # 3) Channel settings (네 student와 동일 포맷)
        in_channels_stage2 = cfg['in_channel']
        in_channels_list = [
            in_channels_stage2 * 2,  # 64
            in_channels_stage2 * 4,  # 128
            in_channels_stage2 * 8,  # 256
        ]
        out_channels = cfg['out_channel']

        # 4) Backbone CBAM
        self.backbone_0_cbam = CBAM(in_channels_list[0], 16)
        self.backbone_1_cbam = CBAM(in_channels_list[1], 16)
        self.backbone_2_cbam = CBAM(in_channels_list[2], 16)
        self.relu_0 = nn.ReLU()
        self.relu_1 = nn.ReLU()
        self.relu_2 = nn.ReLU()

        # 5) BiFPN
        conv_channel_coef = {
            0: [in_channels_list[0], in_channels_list[1], in_channels_list[2]],
            1: [40, 112, 320],
            2: [48, 120, 352],
            3: [48, 136, 384],
            4: [56, 160, 448],
            5: [64, 176, 512],
            6: [72, 200, 576],
            7: [72, 200, 576],
            8: [80, 224, 640],
        }
        self.fpn_num_filters = [out_channels, 256, 112, 160, 224, 288, 384, 384]
        self.fpn_cell_repeats = [3, 4, 5, 6, 7, 7, 8, 8, 8]
        self.compound_coef = 0
        self.bifpn = nn.Sequential(*[
            BiFPN(
                self.fpn_num_filters[self.compound_coef],
                conv_channel_coef[self.compound_coef],
                True if i == 0 else False,
                attention=True if self.compound_coef < 6 else False
            )
            for i in range(self.fpn_cell_repeats[self.compound_coef])
        ])

        # 6) BiFPN CBAM
        self.bif_cbam_0 = CBAM(out_channels, 16)
        self.bif_cbam_1 = CBAM(out_channels, 16)
        self.bif_cbam_2 = CBAM(out_channels, 16)
        self.bif_relu_0 = nn.ReLU()
        self.bif_relu_1 = nn.ReLU()
        self.bif_relu_2 = nn.ReLU()

        # 7) SSH + ChannelShuffle branches
        self.ssh1 = SSH(out_channels, out_channels)
        self.ssh2 = SSH(out_channels, out_channels)
        self.ssh3 = SSH(out_channels, out_channels)

        def _make_cs_branch():
            return nn.Sequential(
                ChannelShuffle(channels=out_channels, groups=2),
                nn.Conv2d(out_channels, out_channels // 2, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, stride=1, padding=1, groups=out_channels // 2, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )

        self.ssh1_cs = _make_cs_branch()
        self.ssh2_cs = _make_cs_branch()
        self.ssh3_cs = _make_cs_branch()

        # 8) Detection heads
        self.ClassHead = self._make_class_head(fpn_num=3, inchannels=out_channels)
        self.BboxHead = self._make_bbox_head(fpn_num=3, inchannels=out_channels)
        self.LandmarkHead = self._make_landmark_head(fpn_num=3, inchannels=out_channels)


    # ------- Heads builders -------
    def _make_class_head(self, fpn_num=3, inchannels=64, anchor_num=2):
        return nn.ModuleList([ClassHead(inchannels, anchor_num) for _ in range(fpn_num)])

    def _make_bbox_head(self, fpn_num=3, inchannels=64, anchor_num=2):
        return nn.ModuleList([BboxHead(inchannels, anchor_num) for _ in range(fpn_num)])

    def _make_landmark_head(self, fpn_num=3, inchannels=64, anchor_num=2):
        return nn.ModuleList([LandmarkHead(inchannels, anchor_num) for _ in range(fpn_num)])


    # ------- Forward -------
    def forward(self, x):
        # 3-scale features
        feats = self.body(x)      # OrderedDict -> {'0':, '1':, '2':} (cfg['return_layers'] 설정에 따름)
        out = list(feats.values())

        # Backbone CBAM + residual
        cbam_0 = self.relu_0(self.backbone_0_cbam(out[0]) + out[0])
        cbam_1 = self.relu_1(self.backbone_1_cbam(out[1]) + out[1])
        cbam_2 = self.relu_2(self.backbone_2_cbam(out[2]) + out[2])
        b_cbam = [cbam_0, cbam_1, cbam_2]

        # BiFPN
        bifpn_out = self.bifpn(b_cbam)    # [P3, P4, P5]

        # BiFPN CBAM + residual
        p3 = self.bif_relu_0(self.bif_cbam_0(bifpn_out[0]) + bifpn_out[0])
        p4 = self.bif_relu_1(self.bif_cbam_1(bifpn_out[1]) + bifpn_out[1])
        p5 = self.bif_relu_2(self.bif_cbam_2(bifpn_out[2]) + bifpn_out[2])

        # SSH + ChannelShuffle
        f1 = self.ssh1_cs(self.ssh1(p3))
        f2 = self.ssh2_cs(self.ssh2(p4))
        f3 = self.ssh3_cs(self.ssh3(p5))
        features = [f1, f2, f3]

        # Heads (teacher도 동일 포맷으로 출력)
        bbox_reg = torch.cat([self.BboxHead[i](features[i]) for i in range(3)], dim=1)
        cls_out  = torch.cat([self.ClassHead[i](features[i]) for i in range(3)], dim=1)
        lmk_reg  = torch.cat([self.LandmarkHead[i](features[i]) for i in range(3)], dim=1)

        if self.phase == 'train':
            output = (bbox_reg, cls_out, lmk_reg)
        else:
            output = (bbox_reg, F.softmax(cls_out, dim=-1), lmk_reg)
        return output


class FeatherFace_resnet50(nn.Module):
    """
    Teacher model: ResNet-50 backbone + FeatherFace head stack (CBAM + BiFPN + SSH + Heads)
    - cfg keys expected:
        cfg['name'] == 'resnet50'
        cfg['pretrain'] : bool (use torchvision pretrained or not)
        cfg['return_layers'] : dict, e.g., {'layer2':'0','layer3':'1','layer4':'2'}
        cfg['in_channel'] : int (e.g., 32 for MobileNet; for ResNet, you used this as a base factor; keep same as student cfg)
        cfg['out_channel'] : int (BiFPN out channels, e.g., 64)
    """
    def __init__(self, cfg, phase='train'):
        super(FeatherFace_resnet50, self).__init__()
        # assert cfg['name'] == 'resnet50', "Teacher must use resnet50 backbone."
        self.phase = phase
        backbone = None
        
        import torchvision.models as models
        backbone = models.resnet50(pretrained=cfg['pretrain']) 
        self.body = _utils.IntermediateLayerGetter(backbone, cfg['return_layers'])
        # 3) Channel settings
        in_channels_stage2 = cfg['in_channel']
        in_channels_list = [
            in_channels_stage2 * 2,  # 64
            in_channels_stage2 * 4,  # 128
            in_channels_stage2 * 8,  # 256
        ]
        out_channels = cfg['out_channel']

        # 4) Backbone CBAM
        self.backbone_0_cbam = CBAM(in_channels_list[0], 16)
        self.backbone_1_cbam = CBAM(in_channels_list[1], 16)
        self.backbone_2_cbam = CBAM(in_channels_list[2], 16)
        self.relu_0 = nn.ReLU()
        self.relu_1 = nn.ReLU()
        self.relu_2 = nn.ReLU()

        # 5) BiFPN
        conv_channel_coef = {
            0: [in_channels_list[0], in_channels_list[1], in_channels_list[2]],
            1: [40, 112, 320],
            2: [48, 120, 352],
            3: [48, 136, 384],
            4: [56, 160, 448],
            5: [64, 176, 512],
            6: [72, 200, 576],
            7: [72, 200, 576],
            8: [80, 224, 640],
        }
        self.fpn_num_filters = [out_channels, 256, 112, 160, 224, 288, 384, 384]
        self.fpn_cell_repeats = [3, 4, 5, 6, 7, 7, 8, 8, 8]
        self.compound_coef = 0
        self.bifpn = nn.Sequential(*[
            BiFPN(
                self.fpn_num_filters[self.compound_coef],
                conv_channel_coef[self.compound_coef],
                True if i == 0 else False,
                attention=True if self.compound_coef < 6 else False
            )
            for i in range(self.fpn_cell_repeats[self.compound_coef])
        ])

        # 6) BiFPN CBAM
        self.bif_cbam_0 = CBAM(out_channels, 16)
        self.bif_cbam_1 = CBAM(out_channels, 16)
        self.bif_cbam_2 = CBAM(out_channels, 16)
        self.bif_relu_0 = nn.ReLU()
        self.bif_relu_1 = nn.ReLU()
        self.bif_relu_2 = nn.ReLU()

        # 7) SSH + ChannelShuffle branches
        self.ssh1 = SSH(out_channels, out_channels)
        self.ssh2 = SSH(out_channels, out_channels)
        self.ssh3 = SSH(out_channels, out_channels)

        def _make_cs_branch():
            return nn.Sequential(
                ChannelShuffle(channels=out_channels, groups=2),
                nn.Conv2d(out_channels, out_channels // 2, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, stride=1, padding=1, groups=out_channels // 2, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )

        self.ssh1_cs = _make_cs_branch()
        self.ssh2_cs = _make_cs_branch()
        self.ssh3_cs = _make_cs_branch()

        # 8) Detection heads (FeatherFace heads 그대로)
        self.ClassHead = self._make_class_head(fpn_num=3, inchannels=out_channels)
        self.BboxHead = self._make_bbox_head(fpn_num=3, inchannels=out_channels)
        self.LandmarkHead = self._make_landmark_head(fpn_num=3, inchannels=out_channels)

    # ------- Heads builders -------
    def _make_class_head(self, fpn_num=3, inchannels=64, anchor_num=2):
        return nn.ModuleList([ClassHead(inchannels, anchor_num) for _ in range(fpn_num)])

    def _make_bbox_head(self, fpn_num=3, inchannels=64, anchor_num=2):
        return nn.ModuleList([BboxHead(inchannels, anchor_num) for _ in range(fpn_num)])

    def _make_landmark_head(self, fpn_num=3, inchannels=64, anchor_num=2):
        return nn.ModuleList([LandmarkHead(inchannels, anchor_num) for _ in range(fpn_num)])

    def forward(self, x):
        # C3, C4, C5
        feats = self.body(x)              # OrderedDict: {'0': C3, '1': C4, '2': C5}
        out = list(feats.values())

        # Backbone CBAM + residual
        cbam_0 = self.relu_0(self.backbone_0_cbam(out[0]) + out[0])
        cbam_1 = self.relu_1(self.backbone_1_cbam(out[1]) + out[1])
        cbam_2 = self.relu_2(self.backbone_2_cbam(out[2]) + out[2])
        b_cbam = [cbam_0, cbam_1, cbam_2]

        # BiFPN
        bifpn_out = self.bifpn(b_cbam)    # list-like [P3, P4, P5]

        # BiFPN CBAM + residual
        p3 = self.bif_relu_0(self.bif_cbam_0(bifpn_out[0]) + bifpn_out[0])
        p4 = self.bif_relu_1(self.bif_cbam_1(bifpn_out[1]) + bifpn_out[1])
        p5 = self.bif_relu_2(self.bif_cbam_2(bifpn_out[2]) + bifpn_out[2])

        # SSH + ChannelShuffle
        f1 = self.ssh1_cs(self.ssh1(p3))
        f2 = self.ssh2_cs(self.ssh2(p4))
        f3 = self.ssh3_cs(self.ssh3(p5))
        features = [f1, f2, f3]

        # Heads (teacher도 동일한 포맷으로 출력해 주면 KD 때 정렬이 쉬움)
        bbox_reg = torch.cat([self.BboxHead[i](features[i]) for i in range(3)], dim=1)
        cls_out  = torch.cat([self.ClassHead[i](features[i]) for i in range(3)], dim=1)
        lmk_reg  = torch.cat([self.LandmarkHead[i](features[i]) for i in range(3)], dim=1)
        
        if self.phase == 'train':
            output = (bbox_reg, cls_out, lmk_reg)
        else:
            output = (bbox_reg, F.softmax(cls_out, dim=-1), lmk_reg)
        return output
    
# class FeatherFace_mobilenet_v3_s(nn.Module):
#     def __init__(self, cfg = None, phase = 'train'):
#         """
#         :param cfg:  Network related settings.
#         :param phase: train or test.
#         """
#         super(FeatherFace_mobilenet_v3_s,self).__init__()

#         self.cfg = cfg
#         self.phase = phase
#         backbone = None
        
#         import timm
#         self.body = timm.create_model('mobilenetv3_small_100.lamb_in1k', pretrained=True, features_only=True, out_indices=(2,3,4))     
#         # self.body = _utils.IntermediateLayerGetter(backbone, cfg['return_layers'])

#         # 3) Channel settings (네 student와 동일 포맷)
#         in_channels_stage2 = cfg['in_channel']
#         in_channels_list = [
#             24, 48, 576
#         ]
#         out_channels = cfg['out_channel']

#         # 4) Backbone CBAM
#         self.backbone_0_cbam = CBAM(in_channels_list[0], 16)
#         self.backbone_1_cbam = CBAM(in_channels_list[1], 16)
#         self.backbone_2_cbam = CBAM(in_channels_list[2], 16)
#         self.relu_0 = nn.ReLU()
#         self.relu_1 = nn.ReLU()
#         self.relu_2 = nn.ReLU()

#         # 5) BiFPN
#         conv_channel_coef = {
#             0: [in_channels_list[0], in_channels_list[1], in_channels_list[2]],
#             1: [40, 112, 320],
#             2: [48, 120, 352],
#             3: [48, 136, 384],
#             4: [56, 160, 448],
#             5: [64, 176, 512],
#             6: [72, 200, 576],
#             7: [72, 200, 576],
#             8: [80, 224, 640],
#         }
#         self.fpn_num_filters = [out_channels, 256, 112, 160, 224, 288, 384, 384]
#         self.fpn_cell_repeats = [3, 4, 5, 6, 7, 7, 8, 8, 8]
#         self.compound_coef = 0
#         self.bifpn = nn.Sequential(*[
#             BiFPN(
#                 self.fpn_num_filters[self.compound_coef],
#                 conv_channel_coef[self.compound_coef],
#                 True if i == 0 else False,
#                 attention=True if self.compound_coef < 6 else False
#             )
#             for i in range(self.fpn_cell_repeats[self.compound_coef])
#         ])

#         # 6) BiFPN CBAM
#         self.bif_cbam_0 = CBAM(out_channels, 16)
#         self.bif_cbam_1 = CBAM(out_channels, 16)
#         self.bif_cbam_2 = CBAM(out_channels, 16)
#         self.bif_relu_0 = nn.ReLU()
#         self.bif_relu_1 = nn.ReLU()
#         self.bif_relu_2 = nn.ReLU()

#         # 7) SSH + ChannelShuffle branches
#         self.ssh1 = SSH(out_channels, out_channels)
#         self.ssh2 = SSH(out_channels, out_channels)
#         self.ssh3 = SSH(out_channels, out_channels)

#         def _make_cs_branch():
#             return nn.Sequential(
#                 ChannelShuffle(channels=out_channels, groups=2),
#                 nn.Conv2d(out_channels, out_channels // 2, kernel_size=1, stride=1, bias=False),
#                 nn.BatchNorm2d(out_channels // 2),
#                 nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, stride=1, padding=1, groups=out_channels // 2, bias=False),
#                 nn.BatchNorm2d(out_channels // 2),
#                 nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, stride=1, bias=False),
#                 nn.BatchNorm2d(out_channels),
#                 nn.ReLU()
#             )

#         self.ssh1_cs = _make_cs_branch()
#         self.ssh2_cs = _make_cs_branch()
#         self.ssh3_cs = _make_cs_branch()

#         # 8) Detection heads
#         self.ClassHead = self._make_class_head(fpn_num=3, inchannels=out_channels)
#         self.BboxHead = self._make_bbox_head(fpn_num=3, inchannels=out_channels)
#         self.LandmarkHead = self._make_landmark_head(fpn_num=3, inchannels=out_channels)


#     # ------- Heads builders -------
#     def _make_class_head(self, fpn_num=3, inchannels=64, anchor_num=2):
#         return nn.ModuleList([ClassHead(inchannels, anchor_num) for _ in range(fpn_num)])

#     def _make_bbox_head(self, fpn_num=3, inchannels=64, anchor_num=2):
#         return nn.ModuleList([BboxHead(inchannels, anchor_num) for _ in range(fpn_num)])

#     def _make_landmark_head(self, fpn_num=3, inchannels=64, anchor_num=2):
#         return nn.ModuleList([LandmarkHead(inchannels, anchor_num) for _ in range(fpn_num)])


#     # ------- Forward -------
#     def forward(self, x):
#         # 3-scale features
#         out = self.body(x)      # OrderedDict -> {'0':, '1':, '2':} (cfg['return_layers'] 설정에 따름)
#         # out = list(feats.values())

#         # print(out[0].shape)
#         # print(out[1].shape)
#         # print(out[2].shape)

#         # Backbone CBAM + residual
#         cbam_0 = self.relu_0(self.backbone_0_cbam(out[0]) + out[0])
#         cbam_1 = self.relu_1(self.backbone_1_cbam(out[1]) + out[1])
#         cbam_2 = self.relu_2(self.backbone_2_cbam(out[2]) + out[2])
#         b_cbam = [cbam_0, cbam_1, cbam_2]

#         # BiFPN
#         bifpn_out = self.bifpn(b_cbam)    # [P3, P4, P5]

#         # BiFPN CBAM + residual
#         p3 = self.bif_relu_0(self.bif_cbam_0(bifpn_out[0]) + bifpn_out[0])
#         p4 = self.bif_relu_1(self.bif_cbam_1(bifpn_out[1]) + bifpn_out[1])
#         p5 = self.bif_relu_2(self.bif_cbam_2(bifpn_out[2]) + bifpn_out[2])

#         # SSH + ChannelShuffle
#         f1 = self.ssh1_cs(self.ssh1(p3))
#         f2 = self.ssh2_cs(self.ssh2(p4))
#         f3 = self.ssh3_cs(self.ssh3(p5))
#         features = [f1, f2, f3]

#         # Heads (teacher도 동일 포맷으로 출력)
#         bbox_reg = torch.cat([self.BboxHead[i](features[i]) for i in range(3)], dim=1)
#         cls_out  = torch.cat([self.ClassHead[i](features[i]) for i in range(3)], dim=1)
#         lmk_reg  = torch.cat([self.LandmarkHead[i](features[i]) for i in range(3)], dim=1)

#         if self.phase == 'train':
#             output = (bbox_reg, cls_out, lmk_reg)
#         else:
#             output = (bbox_reg, F.softmax(cls_out, dim=-1), lmk_reg)
#         return output