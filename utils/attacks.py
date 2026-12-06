import torch
from tqdm import tqdm
import torchattacks
from autoattack import AutoAttack

from utils.myutils import set_seed, evaluate


def _baseattack(model, attack, test_dataloader, device):
    model.eval()
    correct = 0

    for data, target in tqdm(test_dataloader):
        data, target = data.to(device), target.to(device)
        advdata = attack(data, target)
        with torch.no_grad():
            out = model(advdata)
        correct += evaluate(out, target)

    nums = len(test_dataloader.dataset)
    return correct, nums


def fgsm_attack(model, test_data_loader, device, seed=0, eps=8/255):
    set_seed(seed)
    model.eval()
    fgsm = torchattacks.FGSM(model, eps=eps)
    correct, nums = _baseattack(model, fgsm, test_data_loader, device)
    return correct, nums


def pgd_attack(model, test_data_loader, device, seed=0, eps_iter=None, eps=8/255, nb_iter=10):
    set_seed(seed)
    if eps_iter is None:
        eps_iter = eps / 10
    model.eval()
    pgd = torchattacks.PGD(model, eps=eps, alpha=eps_iter, steps=nb_iter, random_start=True)
    correct, nums = _baseattack(model, pgd, test_data_loader, device)
    return correct, nums


def bim_attack(model, test_data_loader, device, seed=0, eps_iter=None, eps=8/255, nb_iter=10):
    set_seed(seed)
    if eps_iter is None:
        eps_iter = eps / 10
    model.eval()
    bim = torchattacks.BIM(model, eps=eps, alpha=eps_iter, steps=nb_iter)
    correct, nums = _baseattack(model, bim, test_data_loader, device)
    return correct, nums


def mim_attack(model, test_data_loader, device, seed=0, eps_iter=None, eps=8/255, nb_iter=10, decay=1.0):
    set_seed(seed)
    if eps_iter is None:
        eps_iter = eps / 10
    model.eval()
    mim = torchattacks.MIFGSM(model, eps=eps, alpha=eps_iter, steps=nb_iter, decay=decay)
    correct, nums = _baseattack(model, mim, test_data_loader, device)
    return correct, nums


def cw_attack(model, test_data_loader, device, numclass, seed=0, confidence=0, cw_lr=5e-4, max_iterations=1000, initial_const=0.001):
    set_seed(seed)
    model.eval()

    cw = torchattacks.CW(model, c=initial_const, kappa=confidence, steps=max_iterations, lr=cw_lr)
    correct, nums = _baseattack(model, cw, test_data_loader, device)
    return correct, nums


def fab_attack(model, test_data_loader, device, seed=0, nb_iter=10, eps=8/255):
    set_seed(seed)
    model.eval()

    fab = torchattacks.FAB(model, norm='Linf', eps=eps, steps=nb_iter, n_restarts=1, seed=seed)
    correct, nums = _baseattack(model, fab, test_data_loader, device)
    return correct, nums


def aa_attack(model, test_data_loader, device, numclass, seed=0, eps=8/255):
    set_seed(seed)
    model.eval()
    correct = 0
    aa = AutoAttack(model, norm='Linf', eps=eps, version='standard')
    for data, target in tqdm(test_data_loader):
        data, target = data.to(device), target.to(device)
        advdata = aa.run_standard_evaluation(data, target, bs=data.size(0))
        with torch.no_grad():
            out = model(advdata)
        correct += evaluate(out, target)

        del advdata, out, data, target
        torch.cuda.empty_cache()
    nums = len(test_data_loader.dataset)
    return correct, nums