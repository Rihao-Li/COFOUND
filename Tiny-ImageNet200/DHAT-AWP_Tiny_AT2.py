import argparse
import os
import copy
import time
import logging

_cuda_parser = argparse.ArgumentParser(add_help=False)
_cuda_parser.add_argument("--cuda", type=str, default="4, 5")
_cuda_args, _ = _cuda_parser.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_args.cuda

import numpy as np
import yaml
import torch
from torch import nn
import torchattacks

from DHAT_models.imagenet_model import GradCAM, ClassifierOutputTarget
from autoattack import AutoAttack
from torch.optim import SGD
import matplotlib.pyplot as plt
import time
from utils.test import testpgd, testcln
from utils.logger import Logger
from utils.myutils import set_seed, create_path
from datasets.loaddata import Data_loader, get_transform_Tiny
from model.resnet import ResNet18
from utils.myutils import evaluate
from tqdm import tqdm
import torch.nn.functional as F
from process_TinyIN200 import *
from utils_awp import AdvWeightPerturb
from utils.attacks import fgsm_attack, pgd_attack, bim_attack, mim_attack, cw_attack, fab_attack, aa_attack


class Sup_Net(nn.Module):
    def __init__(self, backbone, out_dim=512, numclass1=40):
        super().__init__()
        self.backbone = backbone
        self.linear1 = nn.Linear(out_dim, numclass1)
    def forward(self, data):
        out = self.backbone(data)
        out1 = self.linear1(out)
        return out1

class Sub_Net(nn.Module):
    def __init__(self, backbone, out_dim=512, numclass2=200):
        super().__init__()
        self.backbone = backbone
        self.linear2 = nn.Linear(out_dim, numclass2)
    def forward(self, data):
        out = self.backbone(data)
        out2 = self.linear2(out)
        return out2

class Net(nn.Module):
    def __init__(self, model1, model2):
        super().__init__()
        self.model1 = model1
        self.model2 = model2
        self.softmax = nn.Softmax(dim=1)

    def forward(self, data):
        out1 = self.model1(data)
        out2 = self.model2(data)
        out1_max, _ = torch.max(out1, dim=1, keepdim=True)
        out2_max, _ = torch.max(out2, dim=1, keepdim=True)
        p1 = self.softmax(out1-out1_max)
        p2 = self.softmax(out2-out2_max)
        out = calculate_output(p1, p2, device=args.device)
        return out

def get_learning_rate(optimizer):
    lr=[]
    wd = []
    for param_group in optimizer.param_groups:
        lr.append(param_group['lr'])
        wd.append(param_group['weight_decay'])
    return lr, wd

def Mininal_vector_orthogonalization(x1, x2):
    #TODO: compute_projection of x1 and x2
    projection = torch.matmul(x1, x2.t()) / torch.norm(torch.matmul(x2, x2.t()),p=2)
    return torch.norm(x1-torch.matmul(projection, x2),p=2)/x1.shape[0]


def DHAT_train(model, model1, model2, Segment_net_sup, Segment_net_sub, epoch, optimizer, criterion, train_data_loader, log, device, alpha, beta, awp_adversary1, awp_adversary2):
    model.train()
    model1.train()
    model2.train()
    advlosslist = []
    advcorrect1 = 0
    advcorrect2 = 0
    nums = 0
    for data, target in tqdm(train_data_loader):
        target = target.to(device)
        data = data.to(device)
        super_target = add_superclass_label(target, device=device)

        target_categories_sup = np.array(super_target.cpu())
        targets_segment_sup = [ClassifierOutputTarget(category) for category in target_categories_sup]
        Grad_segment_value_sup = Segment_net_sup(input_tensor=data,
                                             targets=targets_segment_sup,
                                             eigen_smooth=False)
        Sign_mask_sup = (Grad_segment_value_sup > 0.1).astype(np.float32)
        Sign_tensor_sup = torch.Tensor(Sign_mask_sup).unsqueeze(1).to(device)

        target_categories_sub = np.array(target.cpu())
        targets_segment_sub = [ClassifierOutputTarget(category) for category in target_categories_sub]
        Grad_segment_value_sub = Segment_net_sub(input_tensor=data,
                                         targets=targets_segment_sub,
                                         eigen_smooth=False)
        Sign_mask_sub = (Grad_segment_value_sub > 0.1).astype(np.float32)
        Sign_tensor_sub = torch.Tensor(Sign_mask_sub).unsqueeze(1).to(device)

        advdata1 = pag_attacks(model1, data, super_target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=10)
        advdata1_inverse = inverse_pgd_attack(model1, data, super_target, advdata1, step_size=2 / 255, epsilon=4 / 255, perturb_steps=10)

        advdata2 = pag_attacks(model2, data, target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=10)
        advdata2_inverse = inverse_pgd_attack(model2, data, target, advdata2, step_size=2 / 255, epsilon=4 / 255, perturb_steps=10)

        if epoch >= args.awp_warmup:
            awp1 = awp_adversary1.calc_awp(inputs_adv=advdata1, targets=super_target)
            awp_adversary1.perturb(awp1)
            awp2 = awp_adversary2.calc_awp(inputs_adv=advdata2, targets=target)
            awp_adversary2.perturb(awp2)

        benign_outputs1 = model1(advdata1)
        aug_sup = benign_outputs1
        logits_inverse1 = model1(advdata1_inverse)
        logits_inverse_s1 = model1(advdata1_inverse * (1 - Sign_tensor_sup))
        momentum = 1.0
        logit_inverse_refine_sup = logits_inverse1 - logits_inverse_s1 * momentum
        loss_kl1 = F.kl_div((F.softmax(logit_inverse_refine_sup, dim=1) + 1e-12).log(), F.softmax(aug_sup, dim=1) + 1e-12, reduction='batchmean')
        loss_ortho1 = Mininal_vector_orthogonalization(logits_inverse1, logits_inverse_s1)
        loss_CE1 = criterion(benign_outputs1, super_target)
        advloss1 = loss_CE1 + 0.1 * loss_kl1 + 0.1 * loss_ortho1

        benign_outputs2 = model2(advdata2)
        aug_sub = benign_outputs2
        logits_inverse2 = model2(advdata2_inverse)
        logits_inverse_s2 = model2(advdata2_inverse * (1 - Sign_tensor_sub))
        momentum = 1.0
        logit_inverse_refine_sub = logits_inverse2 - logits_inverse_s2 * momentum
        loss_kl2 = F.kl_div((F.softmax(logit_inverse_refine_sub, dim=1) + 1e-12).log(), F.softmax(aug_sub, dim=1) + 1e-12,
                           reduction='batchmean')
        loss_ortho2 = Mininal_vector_orthogonalization(logits_inverse2, logits_inverse_s2)
        loss_CE2 = criterion(benign_outputs2, target)
        advloss2 = loss_CE2 + 0.1 * loss_kl2 + 0.1 * loss_ortho2

        out1 = model1(data)
        out1_max, _ = torch.max(out1, dim=1, keepdim=True)
        p1 = F.softmax(out1 - out1_max, dim=1)
        out2 = model2(data)
        out2_max, _ = torch.max(out2, dim=1, keepdim=True)
        p2 = F.softmax(out2 - out2_max, dim=1)
        div = KL_Divergence(p1, p2, args.device)
        advloss = alpha * advloss1 + beta * advloss2 + 0.01 * div

        optimizer.zero_grad()
        advloss.backward()
        optimizer.step()

        if epoch >= args.awp_warmup:
            awp_adversary1.restore(awp1)
            awp_adversary2.restore(awp2)

        advlosslist.append(advloss.item())
        advcorrect1 += evaluate(benign_outputs1, super_target)
        advcorrect2 += evaluate(benign_outputs2, target)
        nums += len(target)
    log.info("PGD train adv loss:{:.4f},  adv acc1:[{}/{}]{:.2f}%".
             format(np.mean(advlosslist), advcorrect1, nums, np.round(100 * advcorrect1 / nums, 2)))
    log.info("PGD train adv loss:{:.4f},  adv acc2:[{}/{}]{:.2f}%".
             format(np.mean(advlosslist), advcorrect2, nums, np.round(100 * advcorrect2 / nums, 2)))
    log.info("KL_Divergence:{:.4f}".format(div))
    return np.mean(advlosslist)



def test(model, testdata, log, device):
    model.eval()
    correct = 0
    advcor = 0
    all = 0
    attack = torchattacks.PGD(model)
    for data, target in tqdm(testdata):
        data, target = data.to(device), target.to(device)
        with torch.no_grad():
            out = model(data)
        nums = evaluate(out, target)
        correct += nums
        all += len(target)
        advdata = attack(data, target)
        with torch.no_grad():
            advout = model(advdata)
        advnums = evaluate(advout, target)
        advcor += advnums
    log.info("\ncln acc=[{}/{}]{}%".format(correct, all, correct / all *100))
    log.info("\nadv acc=[{}/{}]{}%".format(advcor, all, advcor/all *100))
    return correct, advcor, all

def pag_attacks(model, x_natural, y, step_size=2/255, epsilon=8/255, perturb_steps=10):
    model.eval()
    x_adv = x_natural.detach() + torch.zeros_like(x_natural).uniform_(-epsilon, epsilon)
    x_adv = torch.clamp(x_adv, 0.0, 1.0)
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            logits = model(x_adv)
            cost = F.cross_entropy(logits, y, reduction='mean')
        grad = torch.autograd.grad(cost, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    model.train()
    return x_adv

def inverse_pgd_attack(model, x_natural, y, x_adv, step_size=2/255, epsilon=4/255, perturb_steps=10):
    x_adv_inverse = x_natural.detach() + torch.zeros_like(x_natural).uniform_(-epsilon, epsilon)
    x_adv_inverse = torch.clamp(x_adv_inverse, 0.0, 1.0)
    criterion = nn.CrossEntropyLoss()
    logits_natural = model(x_natural)
    logits_attack = model(x_adv)

    for _ in range(perturb_steps):
        x_adv_inverse.requires_grad = True
        logits_inverse_x = model(x_adv_inverse)
        loss = criterion(logits_inverse_x, y) + F.kl_div(F.log_softmax(logits_inverse_x, dim=1),
                                               F.softmax(logits_natural, dim=1), reduction='batchmean') \
                                    - F.kl_div(F.log_softmax(logits_inverse_x, dim=1),
                                               F.softmax(logits_attack, dim=1), reduction='batchmean')
        grad = torch.autograd.grad(loss, x_adv_inverse)[0]
        perturbation = step_size * torch.sign(grad.detach())
        x_adv_inverse = x_adv_inverse.detach() - perturbation
        x_adv_inverse = torch.min(torch.max(x_adv_inverse, x_natural - epsilon), x_natural + epsilon)
        x_adv_inverse = torch.clamp(x_adv_inverse, 0, 1)

    return x_adv_inverse.detach()


def main():
    ## data
    transforms = get_transform_Tiny()
    dataloader = Data_loader(args.dataset, log, train_transform= transforms["train"], test_transform= transforms["test"])
    train_data_loader, test_data_loader = dataloader(train_batchsize= args.train_batchsize, test_batchsize= args.test_batchsize, train_shuffle= True, test_shuffle= False)

    backbone1 = ResNet18(input_channels=3)
    backbone2 = ResNet18(input_channels=3)
    model1 = Sup_Net(backbone=backbone1, numclass1=40).to(device=args.device)
    model2 = Sub_Net(backbone=backbone2, numclass2=200).to(device=args.device)
    model = Net(model1, model2).to(device=args.device)

    model1 = nn.DataParallel(model1).to(args.device)
    model2 = nn.DataParallel(model2).to(args.device)
    model = nn.DataParallel(model).to(args.device)

    backbone1_CAM = ResNet18(input_channels=3)
    model1_CAM = Sup_Net(backbone=backbone1_CAM, numclass1=40).to(device=args.device)
    backbone2_CAM = ResNet18(input_channels=3)
    model2_CAM = Sub_Net(backbone=backbone2_CAM, numclass2=200).to(device=args.device)
    # model1_CAM = nn.DataParallel(model1_CAM).to(args.device)
    # model2_CAM = nn.DataParallel(model2_CAM).to(args.device)

    dict1 = torch.load(
        '/data/lrh/code88/Tiny-ImageNet200/results-pgd/resnet18/TinyImageNet200/ST_model_Coarse5/ST_model_Coarse5_TinyImageNet200_pgd.pt',
        map_location=args.device)
    model1_CAM.load_state_dict(dict1)
    model1_CAM.eval()
    Grad_segment_sup = GradCAM(model1_CAM, [model1_CAM.backbone.layer4])

    dict2 = torch.load(
        '/data/lrh/code88/Tiny-ImageNet200/results-pgd/resnet18/TinyImageNet200/ST_model2/ST_model2_TinyImageNet200_pgd.pt',
        map_location=args.device)
    model2_CAM.load_state_dict(dict2)
    model2_CAM.eval()
    Grad_segment_sub = GradCAM(model2_CAM, [model2_CAM.backbone.layer4])


    backbone11 = ResNet18(input_channels=3)
    proxy1 = Sup_Net(backbone=backbone11, numclass1=40).to(device=args.device)
    backbone21 = ResNet18(input_channels=3)
    proxy2 = Sub_Net(backbone=backbone21, numclass2=200).to(device=args.device)
    proxy1 = nn.DataParallel(proxy1).to(args.device)
    proxy2 = nn.DataParallel(proxy2).to(args.device)

    criterion = nn.CrossEntropyLoss(reduction= 'mean')
    optimizer = SGD(model.parameters(),  lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)

    proxy_opt1 = torch.optim.SGD(proxy1.parameters(), lr=0.05)
    awp_adversary1 = AdvWeightPerturb(model=model1, proxy=proxy1, proxy_optim=proxy_opt1, gamma=args.awp_gamma)
    proxy_opt2 = torch.optim.SGD(proxy2.parameters(), lr=0.01)
    awp_adversary2 = AdvWeightPerturb(model=model2, proxy=proxy2, proxy_optim=proxy_opt2, gamma=args.awp_gamma)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[int(args.epochs*0.4), int(args.epochs*0.6), int(args.epochs*0.8)], gamma=0.1)
    log.info(str(model))
    gcorrect = 0
    start_time = time.time()
    for epoch in range(args.epochs):
        log.info("*"*30 + f"Epoch {epoch}" + "*"*30)
        print("LR:", get_learning_rate(optimizer=optimizer))

        DHAT_train(model, model1, model2, Grad_segment_sup, Grad_segment_sub, epoch, optimizer, criterion, train_data_loader, log, args.device, alpha=args.alpha, beta=args.beta, awp_adversary1 = awp_adversary1, awp_adversary2 = awp_adversary2)
        scheduler.step()
        if(epoch < 75):
            continue
        correct1, advcor1, all1 = test(model, test_data_loader, log, args.device)
        if(advcor1 > gcorrect):
            gcorrect = advcor1
            best_dict = copy.deepcopy(model.state_dict())
    end_time = time.time()
    torch.save(model.state_dict(), os.path.join(args.bestmodel_dir, f"current_{epoch}.pt"))
    total_time = end_time - start_time
    log.info("Training time: [{}/{}]{}s".format(total_time, args.epochs, total_time/args.epochs))
    last_dict = copy.deepcopy(model.state_dict())
    bestpath = os.path.join(args.bestmodel_dir, args.bestmodel_name)
    torch.save(best_dict, bestpath)
    log.highlight(f"The best model is saved in {os.path.abspath(bestpath)}")

    ## Test
    for idx, model_dict in enumerate([best_dict, last_dict]):
        if(idx == 0):
            log.info("Test the best model")
        else:
            log.info("Test the last model")
        model.load_state_dict(model_dict)

        ## Testing
        log.info("*"*30 +" Test performance of model " + "*"*30)
        ## cln
        set_seed(args.seed)
        # correct, nums = testcln(model, test_data_loader, log, args.device)
        # advcorrect, nums = testpgd(model, test_data_loader, log, args.device)
        # adversary1 = AutoAttack(model, norm='Linf', eps=8/255, version='standard')
        # adversary2 = AutoAttack(Total_model, norm='Linf', eps=8 / 255, version='standard')
        datas = []
        targets = []
        set_seed(0)
        for data, target in test_data_loader:
            datas.append(data.to(args.device))
            targets.append(target.to(args.device))
        datas = torch.cat(datas, dim=0)
        targets = torch.cat(targets, dim=0)
        # adversary1.run_standard_evaluation(datas, targets, bs=128)
        # adversary2.run_standard_evaluation(datas, targets, bs=128)
        accs = []

        correct, nums = testcln(model, test_data_loader, log, args.device)
        advcorrect, nums = testpgd(model, test_data_loader, log, args.device)
        accs.append(correct)

        ## Furter testing
        log.info("*" * 30 + " FGSM " + "*" * 30)
        advcorrect, nums = fgsm_attack(model, test_data_loader, args.device, seed=args.seed)
        log.info("Test FGSM attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect / nums, 4)))
        accs.append(advcorrect)

        log.info("*" * 30 + " PGD " + "*" * 30)
        advcorrect, nums = pgd_attack(model, test_data_loader, eps_iter=2 / 255, nb_iter=10, device=args.device,
                                      seed=args.seed)
        log.info("Test PGD attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect / nums, 4)))
        accs.append(advcorrect)

        log.info("*" * 30 + " BIM " + "*" * 30)
        advcorrect, nums = bim_attack(model, test_data_loader, eps_iter=2 / 255, nb_iter=10, device=args.device,
                                      seed=args.seed)
        log.info("Test BIM attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect / nums, 4)))
        accs.append(advcorrect)

        log.info("*" * 30 + " MIM " + "*" * 30)
        advcorrect, nums = mim_attack(model, test_data_loader, eps_iter=2 / 255, nb_iter=10, device=args.device,
                                      seed=args.seed)
        log.info("Test MIM attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect / nums, 4)))
        accs.append(advcorrect)

        # log.info("*"*30 +" C&W " + "*"*30)
        # advcorrect, nums = cw_attack(Sub_model, test_data_loader, args.device, numclass= 100, seed= args.seed)
        # log.info("Test C&W attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect/nums, 4)))
        # accs.append(advcorrect)
        #
        # log.info("*"*30 +" FAB " + "*"*30)
        # advcorrect, nums = fab_attack(Sub_model, test_data_loader, args.device, seed= args.seed)
        # log.info("Test FAB attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect/nums, 4)))
        # accs.append(advcorrect)

        log.info("*"*30 +" AA " + "*"*30)
        advcorrect, nums = aa_attack(model, test_data_loader, args.device, numclass= 200, seed= args.seed)
        log.info("Test AA attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect/nums, 4)))
        accs.append(advcorrect)

        log.info("*"*30 +" All test results " + "*"*30)
        print(np.round(np.array(accs)/nums*100, 2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PGD-AT')
    parser.add_argument('--dataset', default='TinyImageNet200', help='dataset : cifar10 | cifar100 | svhn | mnist | TinyImageNet200')
    parser.add_argument('--lr', type=float, default=0.1, help='learning rate')
    parser.add_argument('--wd', type=float, default=5e-4, help='weight decay')
    # parser.add_argument('--cuda', type=str, default="0, 1, 2", help='no. of cuda')
    parser.add_argument('--log-name', type=str, default="output.log", help='log name')
    parser.add_argument('--base-dir', type=str, default="./results-pgd/resnet18/", help='all results are put in the subfolder')
    parser.add_argument('--train-batchsize', type=int, default="128", help='batch size for training')
    parser.add_argument('--test-batchsize', type=int, default="128", help='batch size for testing')
    parser.add_argument('--epochs', type=int, default=200, help='training epochs')
    parser.add_argument('--seed', type=int, default=0, help='default: 0')
    parser.add_argument('--alpha', type=int, default=5/6, help='default: 5/6')
    parser.add_argument('--beta', type=int, default=1/6, help='default: 1/6')
    parser.add_argument('--awp-gamma', default=0.01, type=float)
    parser.add_argument('--awp-warmup', default=100, type=int)

    args = parser.parse_args()
    # os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda
    set_seed(args.seed)
    ## global variable
    args.base_dir = os.path.join(args.base_dir, args.dataset)
    args.bestmodel_dir = os.path.join(args.base_dir, f"DHAT5-AWP_model_AT2")
    args.bestmodel_name = f"DHAT5-AWP_model_AT2_{args.dataset}_pgd.pt"
    create_path(args.bestmodel_dir)

    log = Logger(logname= args.log_name, logdir= os.path.join(args.base_dir, "logs"))
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Paramters are listed as follows:")
    log.info(str(args))
    main()