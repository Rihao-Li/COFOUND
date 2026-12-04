import sys
sys.path.append("../../..")

import argparse
import os
import copy

import numpy as np
import torch
from torch import nn
import torchattacks
from torch.optim import SGD

import time
from utils.logger import Logger
from utils.myutils import set_seed, create_path
from datasets.loaddata import Data_loader, get_transform_Tiny
from model.resnet import ResNet18
from utils.myutils import evaluate
from tqdm import tqdm
import torch.nn.functional as F
from process_TinyIN200 import *
from utils_awp_DKL import TradesAWP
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

def dkl_loss(logits_nat, logits_adv, weight, alpha, beta):
    num_classes = logits_nat.size(1)
    delta_n = logits_nat.view(-1, num_classes, 1) - logits_nat.view(-1, 1, num_classes)
    delta_a = logits_adv.view(-1, num_classes, 1) - logits_adv.view(-1, 1, num_classes)

    loss_mse = 0.25 * (torch.pow(delta_n - delta_a, 2) * weight).sum() / logits_nat.size(0)
    loss_sce = -(F.softmax(logits_nat, dim=1).detach() * F.log_softmax(logits_adv, dim=-1)).sum(1).mean()
    return beta * loss_mse + alpha * loss_sce


def cross_entropy(logits_nat, target, smooth=0.1):
    num_classes = logits_nat.size(1)
    onehot = F.one_hot(target, num_classes).float()
    onehot_sm = onehot * (1 - smooth) + (1 - onehot) * smooth / (num_classes - 1)
    loss_sce = - (onehot_sm * F.log_softmax(logits_nat, dim=-1)).sum(1).mean()
    return loss_sce


def DKL_train_AT2(model, model1, model2, epoch, optimizer, criterion, train_data_loader, log, device, alpha, beta, awp_adversary1, awp_adversary2, weight1=None, weight2=None):
    model.train()
    model1.train()
    model2.train()
    advlosslist = []
    advcorrect1 = 0
    advcorrect2 = 0
    nums = 0
    NUM_CLASSES1 = 40
    NUM_CLASSES2 = 200
    WEIGHT1 = torch.zeros(NUM_CLASSES1, NUM_CLASSES1, ).cuda()
    weight1 = weight1 if weight1 is not None else torch.ones(NUM_CLASSES1, NUM_CLASSES1).cuda() / NUM_CLASSES1
    WEIGHT2 = torch.zeros(NUM_CLASSES2, NUM_CLASSES2, ).cuda()
    weight2 = weight2 if weight2 is not None else torch.ones(NUM_CLASSES2, NUM_CLASSES2).cuda() / NUM_CLASSES2
    for data, target in tqdm(train_data_loader):
        target = target.to(device)
        data = data.to(device)
        super_target = add_superclass_label(target, device=device)
        with torch.no_grad():
            onehot1 = F.one_hot(super_target, NUM_CLASSES1).float()
            s_n1 = onehot1 @ weight1
            sample_weight1 = s_n1.view(-1, NUM_CLASSES1, 1) @ s_n1.view(-1, 1, NUM_CLASSES1)
            onehot2 = F.one_hot(target, NUM_CLASSES2).float()
            s_n2 = onehot2 @ weight2
            sample_weight2 = s_n2.view(-1, NUM_CLASSES2, 1) @ s_n2.view(-1, 1, NUM_CLASSES2)
        advdata1 = pag_attacks(model1, data, super_target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=args.perturb_steps, weight = sample_weight1)
        advdata2 = pag_attacks(model2, data, target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=args.perturb_steps, weight = sample_weight2)

        if epoch >= args.awp_warmup:
            awp1 = awp_adversary1.calc_awp(inputs_adv=advdata1, inputs_clean=data, targets=super_target, alpha=args.DKL_alpha, beta=args.DKL_beta, weight=sample_weight1)
            awp_adversary1.perturb(awp1)
            awp2 = awp_adversary2.calc_awp(inputs_adv=advdata2, inputs_clean=data, targets=target, alpha=args.DKL_alpha, beta=args.DKL_beta, weight=sample_weight2)
            awp_adversary2.perturb(awp2)

        out1 = model1(data)
        advout1 = model1(advdata1)
        advcorrect1 += evaluate(advout1, super_target)
        with torch.no_grad():
            # update
            WEIGHT1 = WEIGHT1 + (onehot1.t() @ F.softmax(out1.clone().detach() / args.T, dim=-1))
        loss_robust1 = dkl_loss(out1, advout1, sample_weight1, args.DKL_alpha, args.DKL_beta)
        loss_natural1 = F.cross_entropy(out1, super_target)
        advloss1 = loss_natural1 + loss_robust1

        out2 = model2(data)
        advout2 = model2(advdata2)
        advcorrect2 += evaluate(advout2, target)
        with torch.no_grad():
            # update
            WEIGHT2 = WEIGHT2 + (onehot2.t() @ F.softmax(out2.clone().detach() / args.T, dim=-1))
        loss_robust2 = dkl_loss(out2, advout2, sample_weight2, args.DKL_alpha, args.DKL_beta)
        loss_natural2 = F.cross_entropy(out2, target)
        advloss2 = loss_natural2 + loss_robust2

        out1_max, _ = torch.max(out1, dim=1, keepdim=True)
        p1 = F.softmax(out1 - out1_max, dim=1)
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
        nums += len(target)
    log.info("PGD train adv loss:{:.4f},  adv acc1:[{}/{}]{:.2f}%".
             format(np.mean(advlosslist), advcorrect1, nums, np.round(100*advcorrect1/nums,2)))
    log.info("PGD train adv loss:{:.4f},  adv acc2:[{}/{}]{:.2f}%".
             format(np.mean(advlosslist), advcorrect2, nums, np.round(100 * advcorrect2 / nums, 2)))
    log.info("KL_Divergence:{:.4f}".format(div))
    return np.mean(advlosslist)

def test(Sub_model, testdata, log, device):
    Sub_model.eval()
    correct = 0
    advcor = 0
    all = 0
    attack = torchattacks.PGD(Sub_model)
    for data, target in tqdm(testdata):
        data, target = data.to(device), target.to(device)
        with torch.no_grad():
            out = Sub_model(data)
        nums = evaluate(out, target)
        correct += nums
        all += len(target)
        advdata = attack(data, target)
        with torch.no_grad():
            advout = Sub_model(advdata)
        advnums = evaluate(advout, target)
        advcor += advnums
    log.info("\ncln acc=[{}/{}]{}%".format(correct, all, correct / all *100))
    log.info("\nadv acc=[{}/{}]{}%".format(advcor, all, advcor/all *100))
    return correct, advcor, all

def testcln(model, test_loader, log, device):
    model.eval()
    correct = 0
    total = 0
    for data, target in tqdm(test_loader):
        data, target = data.to(device), target.to(device)
        with torch.no_grad():
            output = model(data)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    log.info("Test clean acc [{}/{}]{:.4%}".format(correct, total, correct / total))
    return correct, total

def pag_attacks(model, x_natural, y, step_size=2/255, epsilon=8/255, perturb_steps=10, weight=None):
    model.eval()
    x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).cuda().detach()
    x_adv = torch.clamp(x_adv, 0.0, 1.0)
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_kl = dkl_loss(model(x_natural), model(x_adv), weight, 1.0, 1.0)
        grad = torch.autograd.grad(loss_kl, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    model.train()
    return x_adv

def main():
    ## data
    transforms = get_transform_Tiny()
    dataloader1 = Data_loader(args.dataset, log, train_transform= transforms["train"], test_transform= transforms["test"])
    train_data_loader, test_data_loader = dataloader1(train_batchsize= args.train_batchsize, test_batchsize= args.test_batchsize, train_shuffle= True, test_shuffle= False)

    backbone1 = ResNet18(input_channels=3)
    backbone2 = ResNet18(input_channels=3)
    model1 = Sup_Net(backbone=backbone1, numclass1=40).to(device=args.device)
    model2 = Sub_Net(backbone=backbone2, numclass2=200).to(device=args.device)
    model = Net(model1, model2).to(device=args.device)
    model1 = nn.DataParallel(model1).to(args.device)
    model2 = nn.DataParallel(model2).to(args.device)
    model = nn.DataParallel(model).to(args.device)

    backbone11 = ResNet18(input_channels=3)
    proxy1 = Sup_Net(backbone=backbone11, numclass1=40).to(device=args.device)
    backbone21 = ResNet18(input_channels=3)
    proxy2 = Sub_Net(backbone=backbone21, numclass2=200).to(device=args.device)
    proxy1 = nn.DataParallel(proxy1).to(args.device)
    proxy2 = nn.DataParallel(proxy2).to(args.device)

    criterion = nn.CrossEntropyLoss(reduction='mean')
    optimizer = SGD(model.parameters(),  lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)

    proxy_opt1 = torch.optim.SGD(proxy1.parameters(), lr=0.01)
    awp_adversary1 = TradesAWP(model=model1, proxy=proxy1, proxy_optim=proxy_opt1, gamma=args.awp_gamma)
    proxy_opt2 = torch.optim.SGD(proxy2.parameters(), lr=0.01)
    awp_adversary2 = TradesAWP(model=model2, proxy=proxy2, proxy_optim=proxy_opt2, gamma=args.awp_gamma)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[int(args.epochs*0.4), int(args.epochs*0.6), int(args.epochs*0.8)], gamma=0.1)
    log.info(str(model))
    gcorrect = 0
    start_time = time.time()
    for epoch in range(args.epochs):
        log.info("*"*30 + f"Epoch {epoch}" + "*"*30)
        print("LR:", get_learning_rate(optimizer=optimizer))
        DKL_train_AT2(model, model1, model2, epoch, optimizer, criterion, train_data_loader, log, args.device,
                      alpha=args.alpha, beta=args.beta, awp_adversary1 = awp_adversary1, awp_adversary2 = awp_adversary2, weight1=None, weight2=None)
        scheduler.step()
        if(epoch < 80):
            continue
        correct1, advcor1, all1 = test(model, test_data_loader, log, args.device)
        # correct2, advcor2, all2 = test(model2, test_data_loader, log, args.device)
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
        # Sub_model = Sub_Net(model).to(device=args.device)
        # Total_model = Total_Net(model).to(device=args.device)
        ## Testing
        log.info("*"*30 +" Test performance of model " + "*"*30)
        ## cln
        set_seed(args.seed)
        # correct, nums = testcln(Sub_model, test_data_loader, log, args.device)
        # advcorrect, nums = testpgd(Sub_model, test_data_loader, log, args.device)
        # adversary1 = AutoAttack(Sub_model, norm='Linf', eps=8/255, version='standard')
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

        log.info("*"*30 +" All Total_model_test results " + "*"*30)
        print(np.round(np.array(accs)/nums*100, 2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PGD-AT')
    parser.add_argument('--dataset', default='TinyImageNet200', help='dataset : cifar10 | cifar100 | svhn | mnist | TinyImageNet200')
    parser.add_argument('--lr', type=float, default=0.1, help='learning rate')
    parser.add_argument('--wd', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--cuda', type=str, default="3, 4, 5", help='no. of cuda')
    parser.add_argument('--log-name', type=str, default="output.log", help='log name')
    parser.add_argument('--base-dir', type=str, default="./results-pgd/resnet18/", help='all results are put in the subfolder')
    parser.add_argument('--train-batchsize', type=int, default="128", help='batch size for training')
    parser.add_argument('--test-batchsize', type=int, default="128", help='batch size for testing')
    parser.add_argument('--epochs', type=int, default=200, help='training epochs')
    parser.add_argument('--seed', type=int, default=0, help='default: 0')
    parser.add_argument('--alpha', type=int, default=5/6, help='default: 5/6')
    parser.add_argument('--beta', type=int, default=1/6, help='default: 1/6')
    parser.add_argument('--perturb_steps', type=int, default=10, help='default: 10')
    parser.add_argument('--awp-gamma', default=0.01, type=float)
    parser.add_argument('--awp-warmup', default=100, type=int)
    parser.add_argument('--DKL_alpha', default=4.0, type=float,
                        help='regularization, i.e., 1/lambda in TRADES')
    parser.add_argument('--DKL_beta', default=20.0, type=float,
                        help='regularization, i.e., 1/lambda in TRADES')
    parser.add_argument('--T', default=4.0, type=float,
                        help='temperature')
    parser.add_argument('--m', default=1.0, type=float,
                        help='momentum weight')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda
    set_seed(args.seed)
    ## global variable
    args.base_dir = os.path.join(args.base_dir, args.dataset)
    args.bestmodel_dir = os.path.join(args.base_dir, f"DKL_AT2_model")
    args.bestmodel_name = f"DKL_AT2_model{args.dataset}_pgd.pt"
    create_path(args.bestmodel_dir)

    log = Logger(logname= args.log_name, logdir= os.path.join(args.base_dir, "logs"))
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Paramters are listed as follows:")
    log.info(str(args))
    main()