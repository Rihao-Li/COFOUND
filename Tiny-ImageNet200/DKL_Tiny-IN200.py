import argparse
import os
import copy

import numpy as np
import torch
from torch import nn
import torchattacks
from torch.optim import SGD
import matplotlib.pyplot as plt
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


class Net(nn.Module):
    def __init__(self, backbone, out_dim=512, numclass=200):
        super().__init__()
        self.backbone = backbone
        self.linear2 = nn.Linear(out_dim, numclass)
    def forward(self, data):
        out = self.backbone(data)
        out2 = self.linear2(out)
        return out2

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


def DKL_train(model, epoch, optimizer, criterion, train_data_loader, log, device, awp_adversary, weight=None):
    model.train()
    advlosslist = []
    advcorrect = 0
    nums = 0
    NUM_CLASSES = 200
    WEIGHT = torch.zeros(NUM_CLASSES, NUM_CLASSES, ).cuda()
    weight = weight if weight is not None else torch.ones(NUM_CLASSES, NUM_CLASSES).cuda() / NUM_CLASSES

    for data, target in tqdm(train_data_loader):
        target = target.to(device)
        data = data.to(device)
        with torch.no_grad():
            onehot = F.one_hot(target, NUM_CLASSES).float()
            s_n = onehot @ weight
            sample_weight = s_n.view(-1, NUM_CLASSES, 1) @ s_n.view(-1, 1, NUM_CLASSES)
        advdata = pag_attacks(model, data, target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=10, weight = sample_weight)

        if epoch >= args.awp_warmup:
            awp = awp_adversary.calc_awp(inputs_adv=advdata,
                                         inputs_clean=data,
                                         targets=target,
                                         alpha=args.DKL_alpha,
                                         beta=args.DKL_beta,
                                         weight=sample_weight)
            awp_adversary.perturb(awp)
        out = model(data)
        advout = model(advdata)
        with torch.no_grad():
            # update
            WEIGHT = WEIGHT + (onehot.t() @ F.softmax(out.clone().detach() / args.T, dim=-1))
        loss_robust = dkl_loss(out, advout, sample_weight, args.DKL_alpha, args.DKL_beta)
        loss_natural = F.cross_entropy(out, target)
        advloss = loss_natural + loss_robust

        optimizer.zero_grad()
        advloss.backward()
        optimizer.step()

        if epoch >= args.awp_warmup:
            awp_adversary.restore(awp)

        advlosslist.append(advloss.item())
        advcorrect += evaluate(advout, target)
        nums += len(target)
    log.info("PGD train adv loss:{:.4f},  adv acc:[{}/{}]{:.2f}%".
             format(np.mean(advlosslist), advcorrect, nums, np.round(100 * advcorrect / nums, 2)))
    # WEIGHT = WEIGHT / WEIGHT.sum(dim=1, keepdim=True) * args.m + weight * (1 - args.m)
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
    dataloader = Data_loader(args.dataset, log, train_transform= transforms["train"], test_transform= transforms["test"])
    train_data_loader, test_data_loader = dataloader(train_batchsize= args.train_batchsize, test_batchsize= args.test_batchsize, train_shuffle= True, test_shuffle= False)

    backbone = ResNet18(input_channels=3)
    model = Net(backbone=backbone, numclass=200).to(device=args.device)
    model = nn.DataParallel(model).to(args.device)
    backbone1 = ResNet18(input_channels=3)
    proxy = Net(backbone=backbone1, numclass=200).to(device=args.device)
    proxy = nn.DataParallel(proxy).to(args.device)

    criterion = nn.CrossEntropyLoss(reduction= 'mean')
    optimizer = SGD(model.parameters(),  lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    proxy_opt = torch.optim.SGD(proxy.parameters(), lr=0.01)
    awp_adversary = TradesAWP(model=model, proxy=proxy, proxy_optim=proxy_opt, gamma=args.awp_gamma)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[int(args.epochs*0.4), int(args.epochs*0.6), int(args.epochs*0.8)], gamma=0.1)
    log.info(str(model))
    gcorrect = 0
    start_time = time.time()
    for epoch in range(args.epochs):
        log.info("*"*30 + f"Epoch {epoch}" + "*"*30)
        print("LR:", get_learning_rate(optimizer=optimizer))

        DKL_train(model, epoch, optimizer, criterion, train_data_loader, log, args.device, awp_adversary, weight=None)
        scheduler.step()
        if(epoch < 80):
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
    parser.add_argument('--cuda', type=str, default="2, 6, 7", help='no. of cuda')
    parser.add_argument('--log-name', type=str, default="output.log", help='log name')
    parser.add_argument('--base-dir', type=str, default="./results-pgd/resnet18/", help='all results are put in the subfolder')
    parser.add_argument('--train-batchsize', type=int, default="128", help='batch size for training')
    parser.add_argument('--test-batchsize', type=int, default="128", help='batch size for testing')
    parser.add_argument('--epochs', type=int, default=200, help='training epochs')
    parser.add_argument('--seed', type=int, default=0, help='default: 0')
    parser.add_argument('--alpha', type=int, default=5/6, help='default: 5/6')
    parser.add_argument('--beta', type=int, default=1/6, help='default: 1/6')
    parser.add_argument('--awp-gamma', default=0.01, type=float)
    parser.add_argument('--awp-warmup', default=50, type=int)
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
    args.bestmodel_dir = os.path.join(args.base_dir, f"DKL_model")
    args.bestmodel_name = f"DKL_model_{args.dataset}_pgd.pt"
    create_path(args.bestmodel_dir)

    log = Logger(logname= args.log_name, logdir= os.path.join(args.base_dir, "logs"))
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Paramters are listed as follows:")
    log.info(str(args))
    main()