import argparse
import os
import copy

import numpy as np
import torch
from torch import nn
import torchattacks
from autoattack import AutoAttack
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

def distillation_train(model, model_T, epoch, optimizer, criterion, train_data_loader, log, device):
    model.train()
    model_T.eval()
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    advlosslist = []
    advcorrect = 0
    nums = 0
    for data, target in tqdm(train_data_loader):
        target = target.to(device)
        data = data.to(device)
        out = model_T(data)
        advdata = pag_attacks(model, model_T, data, target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=10)
        advout = model(advdata)
        loss_robust = rjs_divergence(advout, out)

        advloss = loss_robust
        optimizer.zero_grad()
        advloss.backward()
        optimizer.step()
        advlosslist.append(advloss.item())
        advcorrect += evaluate(advout, target)
        nums += len(target)
    log.info("PGD train adv loss:{:.4f},  adv acc:[{}/{}]{:.2f}%".
             format(np.mean(advlosslist), advcorrect, nums, np.round(100 * advcorrect / nums, 2)))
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


def testpgd(model, test_loader, log, device, eps=8/255, alpha=2/255, steps=10):
    model.eval()
    correct = 0
    total = 0
    attack = torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps, random_start=True)

    for data, target in tqdm(test_loader):
        data, target = data.to(device), target.to(device)
        adv_data = attack(data, target)
        with torch.no_grad():
            output = model(adv_data)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

    log.info("Test PGD acc [{}/{}]{:.4%}".format(correct, total, correct / total))
    return correct, total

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

def pag_attacks(model, model_T, x_natural, y, step_size=2/255, epsilon=8/255, perturb_steps=10):
    model.eval()
    x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).cuda().detach()
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            logits_natural = model_T(x_natural)
            logits_adv = model(x_adv)
            cost = rjs_divergence(logits_adv, logits_natural)
        grad = torch.autograd.grad(cost, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    model.train()
    return x_adv

def rjs_divergence(logits_p, logits_q, reduction='batchmean'):
    criterion_kl = nn.KLDivLoss(reduction=reduction)
    p = F.softmax(logits_p, dim=1)
    q = F.softmax(logits_q, dim=1)
    m = 0.5 * (p + q)
    loss = 0.5 * criterion_kl(F.log_softmax(logits_p, dim=1), m) + \
           0.5 * criterion_kl(F.log_softmax(logits_q, dim=1), m)
    return loss

def js_divergence(logits_p, logits_q, reduction='batchmean'):
    EPS = 1E-20
    criterion_kl = nn.KLDivLoss(reduction=reduction)
    p = F.softmax(logits_p, dim=1)
    q = F.softmax(logits_q, dim=1)
    m = 0.5 * (p + q)
    loss = 0.5 * criterion_kl(torch.log(m + EPS), p) + \
           0.5 * criterion_kl(torch.log(m + EPS), q)
    return loss

def main():
    ## data
    transforms = get_transform_Tiny()
    dataloader = Data_loader(args.dataset, log, train_transform= transforms["train"], test_transform= transforms["test"])
    train_data_loader, test_data_loader = dataloader(train_batchsize= args.train_batchsize, test_batchsize= args.test_batchsize, train_shuffle= True, test_shuffle= False)

    backbone1 = ResNet18(input_channels=3)
    model_T = Net(backbone=backbone1, numclass=200).to(device=args.device)
    # model_T = nn.DataParallel(model_T).to(args.device)
    backbone2 = ResNet18(input_channels=3)
    model = Net(backbone=backbone2, numclass=200).to(device=args.device)
    # model = nn.DataParallel(model).to(args.device)
    dict = torch.load(
        '/data/lrh/code-main/code_dd/Tiny-ImageNet200/results-pgd/resnet18/TinyImageNet200/ST_model/ST_model_TinyImageNet200_pgd.pt',
        map_location=args.device)
    model_T.load_state_dict(dict)
    model.load_state_dict(dict)
    model = nn.DataParallel(model).to(args.device)
    model_T.eval()
    # for p in model.linear2.parameters():
    #     p.requires_grad = False
    # trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_params = model.parameters()
    optimizer = SGD(trainable_params, lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    criterion = nn.CrossEntropyLoss(reduction= 'mean')
    # optimizer = SGD(model.parameters(),  lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[40, 60, 80, 100, 120, 140], gamma=0.1)
    log.info(str(model))
    gcorrect = 0
    start_time = time.time()
    for epoch in range(args.epochs):
        log.info("*"*30 + f"Epoch {epoch}" + "*"*30)
        print("LR:", get_learning_rate(optimizer=optimizer))
        distillation_train(model, model_T, epoch, optimizer, criterion, train_data_loader, log, args.device)
        scheduler.step()
        if(epoch < 0):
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
        log.info("*"*30 +" FGSM " + "*"*30)
        advcorrect, nums = fgsm_attack(model, test_data_loader, args.device, seed= args.seed)
        log.info("Test FGSM attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect/nums, 4)))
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
    parser.add_argument('--cuda', type=str, default="4, 5", help='no. of cuda')
    parser.add_argument('--log-name', type=str, default="output.log", help='log name')
    parser.add_argument('--base-dir', type=str, default="./results-pgd/resnet18/", help='all results are put in the subfolder')
    parser.add_argument('--train-batchsize', type=int, default="128", help='batch size for training')
    parser.add_argument('--test-batchsize', type=int, default="128", help='batch size for testing')
    parser.add_argument('--epochs', type=int, default=150, help='training epochs')
    parser.add_argument('--seed', type=int, default=0, help='default: 0')


    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda
    set_seed(args.seed)
    ## global variable
    args.base_dir = os.path.join(args.base_dir, args.dataset)
    args.bestmodel_dir = os.path.join(args.base_dir, f"AT_distillation_ST_RJS1")
    args.bestmodel_name = f"AT_distillation_ST_RJS1_{args.dataset}_pgd.pt"
    create_path(args.bestmodel_dir)

    log = Logger(logname= args.log_name, logdir= os.path.join(args.base_dir, "logs"))
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Paramters are listed as follows:")
    log.info(str(args))
    main()