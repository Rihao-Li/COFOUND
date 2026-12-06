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


transl = torch.tensor([[ 0, 8],
                       [ 1, 7],
                       [ 2, 5],
                       [ 3, 4],
                       [ 6, 9]])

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
    order = transf.reshape(-1).to(device)
    inverse_order = torch.argsort(order).to(device)
    A = sub_prob[:, order] * super_prob.unsqueeze(2).expand(-1, -1, 2).reshape(sub_prob.size(0), sub_prob.size(1)).to(device)
    prob = A[:, inverse_order]
    return prob


def KL_Divergence(super_prob, sub_prob, device):
    transf = transl.clone().to(device)
    order = transf.reshape(-1).to(device)
    sub_p2 = sub_prob[:, order].view(sub_prob.size(0), 5, 2).sum(dim=2)
    super_prob = (super_prob + 1e-8) / (super_prob + 1e-8).sum(dim=1, keepdim=True)
    sub_p2 = (sub_p2 + 1e-8) / (sub_p2 + 1e-8).sum(dim=1, keepdim=True)
    kl_divergence = F.kl_div(super_prob.log(), sub_p2, reduction='batchmean')
    return kl_divergence


