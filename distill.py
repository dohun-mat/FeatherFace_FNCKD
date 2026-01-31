import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict
import torch.nn as nn

@dataclass
class KDConfig:
    feat_weight: float = 1.0
    cls_weight: float  = 1.0
    allow_channel_mismatch: bool = False          # 채널 다르면 간이 정렬 허용
    level_weights: Optional[Dict[str, float]] = None  # {"P3":1.0,"P4":1.0,"P5":1.0} 식 가중치(없으면 평균)
    distill_cls_weight : float = 2
    distill_bbox_weight : float = 1
    distill_lmk_weight : float = 1
    distill_weight : float = 0.05
    distill_bifpn_weight : float = 1
    distill_ssh_weight : float = 1
 
    num_gpu = 1
def compute_kd_from_features(s_out, t_out, kd_cfg, adapters, teacher_heads):
    distill_cls_loss = 0
    distill_bbox_loss = 0
    distill_lmk_loss = 0
    distill_bifpn_loss = 0
    distill_ssh_loss = 0

    kld_loss = nn.KLDivLoss(reduction='batchmean')
    T = 4.0 # Temperature

    # 결과를 담을 빈 리스트를 생성합니다.
    s_backbone_cbam_feat_aligned = []

    # s_out['backbone_cbam']의 길이만큼 반복합니다.
    # 예를 들어, s_out['backbone_cbam']에 4개의 피처가 있다면 0, 1, 2, 3 순서로 반복됩니다.
    for i in range(len(s_out['backbone_cbam'])):
        # i번째 피처를 i번째 어댑터에 통과시켜 결과를 계산합니다.
        result = adapters['backbone_cbam'][i](s_out['backbone_cbam'][i])
        
        # 계산된 결과를 리스트에 추가합니다.
        s_backbone_cbam_feat_aligned.append(result)
    
    with torch.no_grad():
            teacher_pred_bifpn = t_out['bifpn']

    for layer in range(3):
        # print(layer)
        # s_backbone_feat = s_out['backbone'][layer]
        # t_backbone_feat = t_out['backbone'][layer]

        # s_backbone_cbam_feat = s_out['backbone_cbam'][layer]
        # t_backbone_cbam_feat = t_out['backbone_cbam'][layer]

        # s_bifpn_feat = s_out['bifpn'][layer]
        # t_bifpn_feat = t_out['bifpn'][layer]

        s_bifpn_cbam_feat = s_out['bifpn_cbam'][layer]
        t_bifpn_cbam_feat = t_out['bifpn_cbam'][layer]

        s_ssh_feat = s_out['ssh'][layer]
        t_ssh_feat = t_out['ssh'][layer]

        s_ssh_cs_feat = s_out['ssh_cs'][layer]
        # t_ssh_feat = t_out['ssh'][layer]

        # print(s_bifpn_feat.shape)
        # print(s_backbone_feat.shape)
        # print(s_bifpn_feat.shape)
        # print(s_bifpn_cbam_feat.shape)
        # print(s_ssh_feat.shape)

        # s_feat_backbone_aligned = adapters['backbone'][layer](s_backbone_feat)
        # s_bifpn_feat_aligned = adapters['bifpn'][layer](s_bifpn_feat)
        s_bifpn_cbam_feat_aligned = adapters['bifpn_cbam'][layer](s_bifpn_cbam_feat)
        # s_ssh_feat_aligned = adapters['ssh'][layer](s_ssh_feat)
        s_ssh_cs_feat_aligned = adapters['ssh_cs'][layer](s_ssh_cs_feat)

        with torch.no_grad():
            # teacher_pred_bifpn = t_out['bifpn'][layer]
            teacher_pred_ssh = t_out['ssh'][layer]
            
            teacher_pred_cls = t_out['classhead'][layer]
            teacher_pred_bbox = t_out['bboxhead'][layer]
            teacher_pred_lmk = t_out['landmarkhead'][layer]

        reused_pred_bif = teacher_heads['t_bif'](s_backbone_cbam_feat_aligned)
        reused_pred_ssh = teacher_heads['t_ssh'][layer](s_bifpn_cbam_feat_aligned)
        
        reused_pred_cls = teacher_heads['cls'][layer](s_ssh_cs_feat_aligned)
        reused_pred_bbox = teacher_heads['bbox'][layer](s_ssh_cs_feat_aligned)
        reused_pred_lmk = teacher_heads['lmk'][layer](s_ssh_cs_feat_aligned)

        reused_pred_ssh_norm = F.normalize(reused_pred_ssh, p=2, dim=1)
        teacher_pred_ssh_norm = F.normalize(teacher_pred_ssh, p=2, dim=1)
        ssh_loss = F.mse_loss(reused_pred_ssh_norm, teacher_pred_ssh_norm)
        
        distill_ssh_loss = distill_ssh_loss + ssh_loss
        
        # -----------------------------------------------------------------------
        soft_targets = F.softmax(teacher_pred_cls / T, dim=-1)
        soft_prob = F.log_softmax(reused_pred_cls / T, dim=-1)
        cls_loss = kld_loss(soft_prob, soft_targets) * (T * T)
        distill_cls_loss = distill_cls_loss + cls_loss

        # 6. 회귀(Regression) 손실 계산 (예: MSE)
        bbox_loss = F.mse_loss(reused_pred_bbox, teacher_pred_bbox)
        lmk_loss = F.mse_loss(reused_pred_lmk, teacher_pred_lmk)
        
        distill_bbox_loss = distill_bbox_loss + bbox_loss
        distill_lmk_loss = distill_lmk_loss + lmk_loss
    
    reused_pred_bif_norm_0 = F.normalize(reused_pred_bif[0], p=2, dim=1)
    reused_pred_bif_norm_1 = F.normalize(reused_pred_bif[1], p=2, dim=1)
    reused_pred_bif_norm_2 = F.normalize(reused_pred_bif[2], p=2, dim=1)

    teacher_pred_bifpn_norm_0 = F.normalize(teacher_pred_bifpn[0], p=2, dim=1)
    teacher_pred_bifpn_norm_1 = F.normalize(teacher_pred_bifpn[1], p=2, dim=1)
    teacher_pred_bifpn_norm_2 = F.normalize(teacher_pred_bifpn[2], p=2, dim=1)

    bifpn_0_loss = F.mse_loss(reused_pred_bif_norm_0, teacher_pred_bifpn_norm_0)
    bifpn_1_loss = F.mse_loss(reused_pred_bif_norm_1, teacher_pred_bifpn_norm_1)
    bifpn_2_loss = F.mse_loss(reused_pred_bif_norm_2, teacher_pred_bifpn_norm_2)
    bifpn_loss = bifpn_0_loss + bifpn_1_loss + bifpn_2_loss
    
    distill_bifpn_loss = distill_bifpn_loss + bifpn_loss
        

    distill_cls_loss = distill_cls_loss * kd_cfg.distill_cls_weight
    distill_bbox_loss = distill_bbox_loss * kd_cfg.distill_bbox_weight
    distill_lmk_loss = distill_lmk_loss * kd_cfg.distill_lmk_weight
    distill_bifpn_loss = distill_bifpn_loss * kd_cfg.distill_bifpn_weight
    distill_ssh_loss = distill_ssh_loss * kd_cfg.distill_ssh_weight

    distill_loss = distill_cls_loss + distill_bbox_loss + distill_lmk_loss + distill_bifpn_loss + distill_ssh_loss
    distill_loss = distill_loss *  kd_cfg.distill_weight
    return distill_loss
