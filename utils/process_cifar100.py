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


transl = torch.tensor([[ 1, 13, 55, 70, 95],
                        [ 4, 32, 67, 73, 91],
                        [54, 62, 72, 82, 92],
                        [ 9,  0, 16, 28, 61],
                        [10, 51, 53, 57, 83],
                        [25, 39, 40, 86, 87],
                        [ 5, 20, 22, 84, 94],
                        [ 6,  7, 41,  8, 24],
                        [ 3, 42, 43, 88, 97],
                        [12, 19, 38, 68, 76],
                        [23, 33, 49, 60, 21],
                        [15, 17, 71, 31, 37],
                        [34, 63, 64, 66, 75],
                        [26, 46, 77, 79, 99],
                        [ 2, 11, 35, 45, 98],
                        [27, 59, 44, 78, 93],
                        [36, 50, 65, 74, 80],
                        [47, 52, 56, 29, 90],
                        [18, 30, 48, 58, 96],
                        [14, 69, 81, 85, 89]])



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
    
def add_superclass_label_SVHN(target, device):
    transf = transl_SVHN.to(device)
    super_label = torch.empty(0).to(device)

    for k in range(target.shape[0]):
        for s in range(transf.shape[0]):
            if target[k] in transf[s]:
                t = torch.tensor([s]).to(device)
                super_label = torch.cat((super_label, t))
    super_label = super_label.long()
    return super_label

def add_superclass_label_cifar10(target, device):
    transf = transl_cifar10.to(device)
    super_label = torch.empty(0).to(device)
    for k in range(target.shape[0]):
        for s in range(transf.shape[0]):
            if target[k] in transf[s]:
                t = torch.tensor([s]).to(device)
                super_label = torch.cat((super_label, t))
    super_label = super_label.long()
    return super_label

def add_superclass_label_MNIST(target, device):
    transf = transl_MNIST.to(device)
    super_label = torch.empty(0).to(device)
    for k in range(target.shape[0]):
        for s in range(transf.shape[0]):
            if target[k] in transf[s]:
                t = torch.tensor([s]).to(device)
                super_label = torch.cat((super_label, t))
    super_label = super_label.long()
    return super_label

class MyDataset(Dataset):
    def __init__(self, data_loader):

        transf = transl.to(device)
        img = torch.empty(0,3,32,32).to(device)
        sub_label = torch.empty(0).to(device)
        super_label = torch.empty(0).to(device)
        
        for i, (data, target) in enumerate(data_loader):
            data, target = data.to(device), target.to(device)
            img = torch.cat((img, data))
            sub_label = torch.cat((sub_label, target))

            for k in range(target.shape[0]):
                for s in range(transf.shape[0]):
                    if target[k] in transf[s]:
                        t = torch.tensor([s]).to(device)
                        super_label = torch.cat((super_label, t))
              
        super_label, sub_label = super_label.long(), sub_label.long()
        self.img = img
        self.super_label = super_label
        self.sub_label = sub_label
    def __getitem__(self, index):
        assert index < len(self.img)
        assert index < len(self.sub_label)
        return self.img[index],self.super_label[index],self.sub_label[index]
    def __len__(self):
        return self.img.shape[0]



def target_to_index(target, nth, device):

    transf = transl.to(device)
    index = target.clone()
    for i in range(len(index)):
        if index[i] in transf[nth]:
            index[i] = torch.where(transf[nth]==index[i])[0]
        else:
            index[i] = 5    # 6class
            # index[i] = random.randint(0,4)   # 5class
    return index

def trans_pred(pred, nth, device):
    
    transf = transl.to(device)
    pred[pred==5] = 100     # 6class
    for k in range(5):
        pred[pred==k] = transf[nth, k]
    return pred


def calculate_output(super_prob, sub_prob, device):
    transf = transl.clone().to(device)
    order = transf.reshape(-1).to(device)
    inverse_order = torch.argsort(order).to(device)
    A = sub_prob[:, order] * super_prob.unsqueeze(2).expand(-1, -1, 5).reshape(sub_prob.size(0), sub_prob.size(1)).to(device)
    prob = A[:, inverse_order]
    return prob


def KL_Divergence(super_prob, sub_prob, device):
    transf = transl.clone().to(device)
    order = transf.reshape(-1).to(device)
    sub_p2 = sub_prob[:, order].view(sub_prob.size(0), 20, 5).sum(dim=2)
    super_prob = (super_prob + 1e-8) / (super_prob + 1e-8).sum(dim=1, keepdim=True)
    sub_p2 = (sub_p2 + 1e-8) / (sub_p2 + 1e-8).sum(dim=1, keepdim=True)
    kl_divergence = F.kl_div(super_prob.log(), sub_p2, reduction='batchmean')
    return kl_divergence

def sub_to_sup(sub_prob, device):
    transf = transl.clone().to(device)
    order = transf.reshape(-1).to(device)
    sub_p2 = sub_prob[:, order].view(sub_prob.size(0), 20, 5).sum(dim=2)
    sub_p2 = (sub_p2 + 1e-8) / (sub_p2 + 1e-8).sum(dim=1, keepdim=True)
    return sub_p2



