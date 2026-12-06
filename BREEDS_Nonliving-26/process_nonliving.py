import torch
import torch.nn.functional as F


# BREEDS Nonliving-26, split=None: 26 coarse classes, 4 fine classes each.
# Fine labels are enumerate(sorted(nonliving104_wnids.txt)), matching Nonliving104.
# Rows follow the official superclass WNID order; columns are sorted fine labels.
transl = torch.tensor([
    [  5,  49,  66,  70],  #  0 bag
    [ 64,  69,  79,  95],  #  1 ball
    [ 19,  20,  38,  89],  #  2 boat
    [ 15,  16,  22,  25],  #  3 body armor
    [ 12,  68,  96,  97],  #  4 bottle
    [ 51,  72,  76,  90],  #  5 bus
    [  3,  54,  67,  71],  #  6 car
    [  7,  35,  73,  86],  #  7 chair
    [ 37,  45,  46,  93],  #  8 coat
    [ 26,  43,  47,  56],  #  9 digital computer
    [ 53,  55,  60,  99],  # 10 dwelling
    [ 21,  62,  82,  98],  # 11 fence
    [ 11,  14,  24,  80],  # 12 hat
    [  0,  40,  58,  91],  # 13 keyboard instrument
    [  8,  17,  42,  78],  # 14 retail store
    [  4,   9,  13,  41],  # 15 outbuilding
    [ 30,  39,  50,  81],  # 16 percussion instrument
    [ 18,  23,  31,  84],  # 17 pot
    [ 29,  85,  87,  92],  # 18 roof
    [  2,  48,  65,  77],  # 19 ship
    [ 44,  52,  59,  74],  # 20 skirt
    [  1,   6,  32,  94],  # 21 stringed instrument
    [ 27,  28,  61,  83],  # 22 timepiece
    [ 33,  36,  63,  88],  # 23 truck
    [ 10,  34,  57,  75],  # 24 wind instrument
    [100, 101, 102, 103],  # 25 squash
], dtype=torch.long)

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
    A = sub_prob[:, order] * super_prob.unsqueeze(2).expand(-1, -1, transf.shape[1]).reshape(sub_prob.size(0), sub_prob.size(1)).to(device)
    prob = A[:, inverse_order]
    return prob


def KL_Divergence(super_prob, sub_prob, device):
    transf = transl.clone().to(device)
    # 将细粒度的顺序拉成一组向量
    order = transf.reshape(-1).to(device)
    sub_p2 = sub_prob[:, order].view(sub_prob.size(0), transf.shape[0], transf.shape[1]).sum(dim=2)
    super_prob = (super_prob + 1e-8) / (super_prob + 1e-8).sum(dim=1, keepdim=True)
    sub_p2 = (sub_p2 + 1e-8) / (sub_p2 + 1e-8).sum(dim=1, keepdim=True)
    kl_divergence = F.kl_div(super_prob.log(), sub_p2, reduction='batchmean')
    return kl_divergence


def sub_to_sup(sub_prob, device):
    transf = transl.clone().to(device)
    # 将细粒度的顺序拉成一组向量
    order = transf.reshape(-1).to(device)
    sub_p2 = sub_prob[:, order].view(sub_prob.size(0), 26, 4).sum(dim=2)
    sub_p2 = (sub_p2 + 1e-8) / (sub_p2 + 1e-8).sum(dim=1, keepdim=True)
    return sub_p2


# def calculate_prob(super_prob, sub_prob, device):
#     transf = transl.clone()
#     prob = torch.empty(super_prob.shape[0], 100).to(device)
#     p = torch.empty(super_prob.shape[0], 100).to(device)
#     for i in range(prob.shape[0]):
#         for j in range(transf.shape[0]):
#             prob[i,transf[j]] = sub_prob[i,transf[j]] * super_prob[i,j]
#         p[i] = prob[i].clone()/sum(prob[i])
#     return p
