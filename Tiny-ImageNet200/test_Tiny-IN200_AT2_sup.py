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
from utils.myutils import set_seed, create_path, evaluate_sup
from datasets.loaddata import Data_loader, get_transform_Tiny
from model.resnet import ResNet18
from utils.myutils import evaluate
from tqdm import tqdm
import torch.nn.functional as F
from process_TinyIN200 import *
from utils.attacks_sup import fgsm_attack, pgd_attack, bim_attack, mim_attack, aa_attack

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

def testcln_sup(model, test_data_loader, log, device):
    model.eval()
    correct = 0
    for data, target in tqdm(test_data_loader):
        ## clean examples
        data, target = data.to(device), target.to(device)
        super_target = add_superclass_label(target, device=device)
        with torch.no_grad():
            out = model(data)
        # correct += evaluate(out, super_target).item()
        correct += evaluate_sup(out, super_target, device).item()

    # nums = len(test_data_loader.dataset.targets)
    nums = len(test_data_loader.dataset)
    log.info("Test cln acc [{}/{}]{:.4%}".format(correct, nums, np.round(correct/nums, 4)))
    return correct, nums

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
    criterion = nn.CrossEntropyLoss(reduction='mean')

    model1 = nn.DataParallel(model1).to(args.device)
    model2 = nn.DataParallel(model2).to(args.device)
    model = nn.DataParallel(model).to(args.device)

    best_dict = torch.load(
        '/data/lrh/code88/Tiny-ImageNet200/results-pgd/resnet18/TinyImageNet200/DHAT5-AWP_model_AT2/DHAT5-AWP_model_AT2_TinyImageNet200_pgd.pt',
        map_location=args.device)
    last_dict = torch.load(
        '/data/lrh/code88/Tiny-ImageNet200/results-pgd/resnet18/TinyImageNet200/DHAT5-AWP_model_AT2/current_199.pt',
        map_location=args.device)

    ## Test
    for idx, model_dict in enumerate([best_dict, last_dict]):
        if(idx == 0):
            log.info("Test the best model")
        else:
            log.info("Test the last model")
        model.load_state_dict(model_dict)
        # coarse_model = CoarseFromFine(model).to(device=args.device)
        coarse_model = model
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

        correct, nums = testcln_sup(coarse_model, test_data_loader, log, args.device)
        accs.append(correct)

        ## Furter testing
        log.info("*"*30 +" FGSM " + "*"*30)
        advcorrect, nums = fgsm_attack(coarse_model, test_data_loader, args.device, seed= args.seed)
        log.info("Test FGSM attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect/nums, 4)))
        accs.append(advcorrect)

        log.info("*" * 30 + " PGD " + "*" * 30)
        advcorrect, nums = pgd_attack(coarse_model, test_data_loader, eps_iter=2 / 255, nb_iter=10, device=args.device,
                                      seed=args.seed)
        log.info("Test PGD attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect / nums, 4)))
        accs.append(advcorrect)

        log.info("*" * 30 + " BIM " + "*" * 30)
        advcorrect, nums = bim_attack(coarse_model, test_data_loader, eps_iter=2 / 255, nb_iter=10, device=args.device,
                                      seed=args.seed)
        log.info("Test BIM attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect / nums, 4)))
        accs.append(advcorrect)

        log.info("*" * 30 + " MIM " + "*" * 30)
        advcorrect, nums = mim_attack(coarse_model, test_data_loader, eps_iter=2 / 255, nb_iter=10, device=args.device,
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
        advcorrect, nums = aa_attack(coarse_model, test_data_loader, args.device, numclass= 200, seed= args.seed)
        log.info("Test AA attack acc [{}/{}]{:.4%}".format(advcorrect, nums, np.round(advcorrect/nums, 4)))
        accs.append(advcorrect)

        log.info("*"*30 +" All Total_model_test results " + "*"*30)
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
    parser.add_argument('--epochs', type=int, default=200, help='training epochs')
    parser.add_argument('--seed', type=int, default=0, help='default: 0')
    parser.add_argument('--perturb_steps', type=int, default=10, help='default: 10')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda
    set_seed(args.seed)
    ## global variable
    args.base_dir = os.path.join(args.base_dir, args.dataset)
    # args.bestmodel_dir = os.path.join(args.base_dir, f"ST_CoF_model")
    # args.bestmodel_name = f"ST_CoF_model{args.dataset}_pgd.pt"
    # create_path(args.bestmodel_dir)

    log = Logger(logname= args.log_name, logdir= os.path.join(args.base_dir, "logs"))
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("Paramters are listed as follows:")
    log.info(str(args))
    main()