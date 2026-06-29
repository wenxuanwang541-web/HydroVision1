import torch
import torch.nn as nn


class SIoULoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target, reduction="mean"):
        pred_x1, pred_y1, pred_x2, pred_y2 = pred.chunk(4, dim=-1)
        target_x1, target_y1, target_x2, target_y2 = target.chunk(4, dim=-1)

        pred_w = pred_x2 - pred_x1
        pred_h = pred_y2 - pred_y1
        target_w = target_x2 - target_x1
        target_h = target_y2 - target_y1

        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)

        inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
        inter_area = inter_w * inter_h

        pred_area = pred_w * pred_h
        target_area = target_w * target_h
        union_area = pred_area + target_area - inter_area

        iou = inter_area / (union_area + self.eps)

        c_x1 = torch.min(pred_x1, target_x1)
        c_y1 = torch.min(pred_y1, target_y1)
        c_x2 = torch.max(pred_x2, target_x2)
        c_y2 = torch.max(pred_y2, target_y2)
        c_w = c_x2 - c_x1
        c_h = c_y2 - c_y1

        rho_x = ((pred_x1 + pred_x2) / 2 - (target_x1 + target_x2) / 2) ** 2
        rho_y = ((pred_y1 + pred_y2) / 2 - (target_y1 + target_y2) / 2) ** 2
        rho = torch.sqrt(rho_x + rho_y)

        c = torch.sqrt(c_w ** 2 + c_h ** 2) + self.eps

        sin_alpha_1 = torch.abs(pred_x2 - pred_x1) / (torch.sqrt((pred_x2 - pred_x1) ** 2 + (pred_y2 - pred_y1) ** 2) + self.eps)
        sin_alpha_2 = torch.abs(target_x2 - target_x1) / (torch.sqrt((target_x2 - target_x1) ** 2 + (target_y2 - target_y1) ** 2) + self.eps)
        sin_alpha = torch.min(sin_alpha_1, sin_alpha_2)
        angle_cost = 1 - 2 * sin_alpha ** 2

        gamma = 2 - angle_cost
        distance_cost = (rho / c) ** gamma

        omega_w = torch.abs(1 - target_w / (pred_w + self.eps))
        omega_h = torch.abs(1 - target_h / (pred_h + self.eps))
        shape_cost = torch.pow(1 - torch.exp(-omega_w), 4) + torch.pow(1 - torch.exp(-omega_h), 4)

        siou = iou - distance_cost - shape_cost
        loss = 1 - siou

        if reduction == "mean":
            return loss.mean()
        elif reduction == "sum":
            return loss.sum()
        else:
            return loss