import argparse
import os
import copy
import time
import logging

_cuda_parser = argparse.ArgumentParser(add_help=False)
_cuda_parser.add_argument("--cuda", type=str, default="1, 2, 3")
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

from utils_awp import AdvWeightPerturb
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

def Mininal_vector_orthogonalization(x1, x2):
    #TODO: compute_projection of x1 and x2
    projection = torch.matmul(x1, x2.t()) / torch.norm(torch.matmul(x2, x2.t()),p=2)
    return torch.norm(x1-torch.matmul(projection, x2),p=2)/x1.shape[0]


def DHAT_train(model, Segment_net, epoch, optimizer, criterion, train_data_loader, log, device, awp_adversary):
    model.train()
    advlosslist = []
    advcorrect = 0
    nums = 0

    for data, target in tqdm(train_data_loader):
        target = target.to(device)
        data = data.to(device)

        target_categories = np.array(target.cpu())
        targets_segment = [ClassifierOutputTarget(category) for category in target_categories]
        Grad_segment_value = Segment_net(input_tensor=data,
                                         targets=targets_segment,
                                         eigen_smooth=False)
        Sign_mask = (Grad_segment_value > 0.1).astype(np.float32)
        Sign_tensor = torch.Tensor(Sign_mask).unsqueeze(1).to(device)

        advdata = pag_attacks(model, data, target, step_size=2 / 255, epsilon=8 / 255, perturb_steps=10)
        advdata_inverse = inverse_pgd_attack(model, data, target, advdata, step_size=2 / 255, epsilon=4 / 255, perturb_steps=10)

        if epoch >= args.awp_warmup:
            awp = awp_adversary.calc_awp(inputs_adv=advdata, targets=target)
            awp_adversary.perturb(awp)

        benign_outputs = model(advdata)
        aug = benign_outputs
        logits_inverse = model(advdata_inverse)
        logits_inverse_s = model(advdata_inverse * (1 - Sign_tensor))
        momentum = 1.0
        logit_inverse_refine = logits_inverse - logits_inverse_s * momentum

        loss_kl = F.kl_div((F.softmax(logit_inverse_refine, dim=1) + 1e-12).log(), F.softmax(aug, dim=1) + 1e-12,
                           reduction='batchmean')
        loss_ortho = Mininal_vector_orthogonalization(logits_inverse, logits_inverse_s)

        loss_CE = criterion(benign_outputs, target)

        advloss = loss_CE + 0.1 * loss_kl + 0.1 * loss_ortho

        optimizer.zero_grad()
        advloss.backward()
        optimizer.step()

        if epoch >= args.awp_warmup:
            awp_adversary.restore(awp)

        advlosslist.append(advloss.item())
        advcorrect += evaluate(benign_outputs, target)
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


    backbone = ResNet18(input_channels=3)
    model = Net(backbone=backbone, numclass=200).to(device=args.device)
    model = nn.DataParallel(model).to(args.device)

    backbone_CAM = ResNet18(input_channels=3)
    model_CAM = Net(backbone=backbone_CAM, numclass=200).to(device=args.device)
    dict = torch.load(
        '/data/lrh/code-main/code_dd/Tiny-ImageNet200/results-pgd/resnet18/TinyImageNet200/ST_model/ST_model_TinyImageNet200_pgd.pt',
        map_location=args.device)
    model_CAM.load_state_dict(dict)
    model_CAM.eval()
    Grad_segment = GradCAM(model_CAM, [model_CAM.backbone.layer4])

    backbone1 = ResNet18(input_channels=3)
    proxy = Net(backbone=backbone1, numclass=200).to(device=args.device)
    proxy = nn.DataParallel(proxy).to(args.device)

    criterion = nn.CrossEntropyLoss(reduction= 'mean')
    optimizer = SGD(model.parameters(),  lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    proxy_opt = torch.optim.SGD(proxy.parameters(), lr=0.01)
    awp_adversary = AdvWeightPerturb(model=model, proxy=proxy, proxy_optim=proxy_opt, gamma=args.awp_gamma)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[int(args.epochs*0.4), int(args.epochs*0.6), int(args.epochs*0.8)], gamma=0.1)
    log.info(str(model))
    gcorrect = 0
    start_time = time.time()
    for epoch in range(args.epochs):
        log.info("*"*30 + f"Epoch {epoch}" + "*"*30)
        print("LR:", get_learning_rate(optimizer=optimizer))

        DHAT_train(model, Grad_segment, epoch, optimizer, criterion, train_data_loader, log, args.device, awp_adversary)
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
    # parser.add_argument('--cuda', type=str, default="6, 7", help='no. of cuda')
    parser.add_argument('--log-name', type=str, default="output.log", help='log name')
    parser.add_argument('--base-dir', type=str, default="./results-pgd/resnet18/", help='all results are put in the subfolder')
    parser.add_argument('--train-batchsize', type=int, default="128", help='batch size for training')
    parser.add_argument('--test-batchsize', type=int, default="128", help='batch size for testing')
    parser.add_argument('--epochs', type=int, default=200, help='training epochs')
    parser.add_argument('--seed', type=int, default=0, help='default: 0')
    parser.add_argument('--awp-gamma', default=0.01, type=float)
    parser.add_argument('--awp-warmup', default=100, type=int)


    args = parser.parse_args()
    # os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda
    set_seed(args.seed)
    ## global variable
    args.base_dir = os.path.join(args.base_dir, args.dataset)
    args.bestmodel_dir = os.path.join(args.base_dir, f"DHAT2-AWP_model")
    args.bestmodel_name = f"DHAT2-AWP_model_{args.dataset}_pgd.pt"
    create_path(args.bestmodel_dir)

    log = Logger(logname= args.log_name, logdir= os.path.join(args.base_dir, "logs"))
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Paramters are listed as follows:")
    log.info(str(args))
    main()