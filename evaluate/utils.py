import numpy as np
import torch
import os
from glob import glob



def calculate_point2Line_distance(pred_pivot, gt_pivot, gt_axis):
    v = pred_pivot - gt_pivot  # 
    proj = (v * gt_axis).sum(axis=-1, keepdims=True) * gt_axis  # projection onto axis 
    perp = v - proj  # perpendicular vector 
    dist = np.linalg.norm(perp, axis=-1)  # 
    return dist * 100  # convert to cm



def calculate_axis_error(pred_axis, gt_axis):
    axis_error = np.arccos(np.clip(np.abs(np.dot(pred_axis, gt_axis)), -1.0, 1.0))
    joint_ori_error = np.rad2deg(axis_error)
    return joint_ori_error



def confusion_matrix(preds, labels, num_classes):
    hist = (
        torch.bincount(
            num_classes * labels + preds,
            minlength=num_classes ** 2,
        )
        .reshape(num_classes, num_classes)
        .float()
    )
    return hist

def compute_IoU_from_cmatrix(hist, ignore_index=None):
    """Computes the Intersection over Union (IoU).
    Args:
        hist: confusion matrix.
    Returns:
        m_IoU, fw_IoU, and matrix IoU
    """
    if ignore_index is not None:
        hist[ignore_index] = 0.0
    intersection = torch.diag(hist)
    union = hist.sum(dim=1) + hist.sum(dim=0) - intersection
    IoU = intersection.float() / union.float()
    IoU[union == 0] = 1.0
    if ignore_index is not None:
        IoU = torch.cat((IoU[:ignore_index], IoU[ignore_index+1:]))
    m_IoU = torch.mean(IoU[union > 0]).item()
    fw_IoU = (
        torch.sum(intersection) / (2 * torch.sum(hist) - torch.sum(intersection))
    ).item()
    return m_IoU, fw_IoU, IoU
