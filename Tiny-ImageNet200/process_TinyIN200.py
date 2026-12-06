import sys
sys.path.append("../..")

import torch
import numpy as np
import dill
import utils.utils as utils
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from datasets.load_dataset import data_loader
import torch.nn.functional as F

transl = torch.tensor([
        [22, 55, 5, 183, 160],
        [177, 174, 125, 141, 43],
        [161, 67, 68, 94, 164],
        [33, 100, 165, 151, 89],
        [115, 41, 35, 116, 182],
        [135, 78, 39, 11, 194],
        [66, 131, 0, 102, 184],
        [14, 76, 113, 87, 180],
        [181, 48, 51, 105, 13],
        [42, 37, 17, 101, 120],
        [175, 158, 73, 27, 159],
        [57, 32, 199, 44, 63],
        [74, 185, 134, 38, 189],
        [145, 133, 65, 6, 179],
        [147, 93, 187, 50, 142],
        [197, 72, 156, 155, 124],
        [190, 69, 99, 84, 80],
        [31, 106, 70, 171, 110],
        [123, 166, 26, 146, 157],
        [103, 88, 85, 12, 153],
        [154, 150, 140, 52, 86],
        [59, 83, 163, 193, 24],
        [91, 108, 172, 61, 138],
        [196, 114, 191, 21, 169],
        [77, 64, 29, 81, 186],
        [20, 19, 10, 58, 127],
        [98, 9, 176, 90, 178],
        [45, 96, 49, 92, 1],
        [132, 54, 3, 128, 97],
        [15, 148, 129, 111, 47],
        [82, 30, 36, 117, 130],
        [137, 112, 119, 136, 162],
        [71, 144, 139, 62, 75],
        [79, 152, 122, 18, 104],
        [168, 2, 118, 109, 95],
        [126, 173, 143, 53, 28],
        [121, 40, 167, 198, 188],
        [107, 149, 4, 46, 170],
        [192, 16, 23, 8, 60],
        [7, 34, 56, 25, 195],
], dtype=torch.long)  # shape: (40, 5), values 0..199, all unique

def add_superclass_label(target, device):
    transf = transl.to(device)
    super_label = torch.empty(0).to(device)
    for k in range(target.shape[0]):
        for s in range(transf.shape[0]):
            if target[k] in transf[s]:
                t = torch.tensor([s]).to(device)
                super_label = torch.cat((super_label, t))
    super_label = super_label.long()
    return super_label


def calculate_output(super_prob, sub_prob, device):
    transf = transl.clone().to(device)
    # 将细粒度的顺序拉成一组向量
    order = transf.reshape(-1).to(device)
    # 创建逆索引向量
    inverse_order = torch.argsort(order).to(device)
    A = sub_prob[:, order] * super_prob.unsqueeze(2).expand(-1, -1, 5).reshape(sub_prob.size(0), sub_prob.size(1)).to(device)
    prob = A[:, inverse_order]
    return prob


def KL_Divergence(super_prob, sub_prob, device):
    transf = transl.clone().to(device)
    # 将细粒度的顺序拉成一组向量
    order = transf.reshape(-1).to(device)
    sub_p2 = sub_prob[:, order].view(sub_prob.size(0), 40, 5).sum(dim=2)
    super_prob = (super_prob + 1e-8) / (super_prob + 1e-8).sum(dim=1, keepdim=True)
    sub_p2 = (sub_p2 + 1e-8) / (sub_p2 + 1e-8).sum(dim=1, keepdim=True)
    kl_divergence = F.kl_div(super_prob.log(), sub_p2, reduction='batchmean')
    return kl_divergence


