import torch
from tqdm import tqdm
import torchattacks
from autoattack.autoattack import AutoAttack
from process_cifar100 import *
from utils.myutils import set_seed, evaluate_sup


def _baseattack(model, attack, test_dataloader, device):
    model.eval()
    correct = 0

    for data, target in tqdm(test_dataloader):
        data, target = data.to(device), target.to(device)
        super_target = add_superclass_label(target, device=device)
        advdata = attack(data, super_target)
        with torch.no_grad():
            out = model(advdata)
        correct += evaluate_sup(out, super_target, device).item()

    nums = len(test_dataloader.dataset)
    return correct, nums


def fgsm_attack(model, model_target, test_data_loader, device, seed=0, eps=8/255):
    set_seed(seed)
    model.eval()
    model_target.eval()
    fgsm = torchattacks.FGSM(model_target, eps=eps)
    correct, nums = _baseattack(model, fgsm, test_data_loader, device)
    return correct, nums


def pgd_attack(model, model_target, test_data_loader, device, seed=0, eps_iter=None, eps=8/255, nb_iter=10):
    set_seed(seed)
    if eps_iter is None:
        eps_iter = eps / 10
    model.eval()
    model_target.eval()
    pgd = torchattacks.PGD(model_target, eps=eps, alpha=eps_iter, steps=nb_iter, random_start=True)
    correct, nums = _baseattack(model, pgd, test_data_loader, device)
    return correct, nums


def bim_attack(model, model_target, test_data_loader, device, seed=0, eps_iter=None, eps=8/255, nb_iter=10):
    set_seed(seed)
    if eps_iter is None:
        eps_iter = eps / 10
    model.eval()
    model_target.eval()
    bim = torchattacks.BIM(model_target, eps=eps, alpha=eps_iter, steps=nb_iter)
    correct, nums = _baseattack(model, bim, test_data_loader, device)
    return correct, nums


def mim_attack(model, model_target, test_data_loader, device, seed=0, eps_iter=None, eps=8/255, nb_iter=10, decay=1.0):
    set_seed(seed)
    if eps_iter is None:
        eps_iter = eps / 10
    model.eval()
    model_target.eval()
    mim = torchattacks.MIFGSM(model_target, eps=eps, alpha=eps_iter, steps=nb_iter, decay=decay)
    correct, nums = _baseattack(model, mim, test_data_loader, device)
    return correct, nums


def cw_attack(model, model_target, test_data_loader, device, numclass, seed=0, confidence=0, cw_lr=5e-4, max_iterations=1000, initial_const=0.001):
    set_seed(seed)
    model.eval()
    model_target.eval()

    cw = torchattacks.CW(model_target, c=initial_const, kappa=confidence, steps=max_iterations, lr=cw_lr)
    correct, nums = _baseattack(model, cw, test_data_loader, device)
    return correct, nums


def fab_attack(model, model_target, test_data_loader, device, seed=0, nb_iter=10, eps=8/255):
    set_seed(seed)
    model.eval()
    model_target.eval()

    fab = torchattacks.FAB(model_target, norm='Linf', eps=eps, steps=nb_iter, n_restarts=1, seed=seed)
    correct, nums = _baseattack(model, fab, test_data_loader, device)
    return correct, nums


def aa_attack(model, model_target, test_data_loader, device, numclass, seed=0, eps=8/255):
    set_seed(seed)
    model.eval()
    model_target.eval()
    correct = 0
    aa = AutoAttack(model_target, norm='Linf', eps=eps, version='standard')
    for data, target in tqdm(test_data_loader):
        data, target = data.to(device), target.to(device)
        super_target = add_superclass_label(target, device=device)
        advdata = aa.run_standard_evaluation(data, target, bs=data.size(0))
        with torch.no_grad():
            out = model(advdata)
        correct += evaluate_sup(out, super_target, device).item()

        del advdata, out, data, target, super_target
        torch.cuda.empty_cache()
    nums = len(test_data_loader.dataset)
    return correct, nums