import numpy as np
from tqdm import tqdm
from utils.myutils import evaluate, set_seed, evaluate_sup
import torch
import torchattacks
from cifar10code.process_cifar10 import *
# from cifar100code.process_cifar100 import *
# from process_TinyIN200 import *
# from process_nonliving import *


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


