import logging
import os
import random
import numpy as np
import torch
# from process_TinyIN200 import *
# from process_cifar100 import *
from process_cifar10 import *
# from process_nonliving import *

def create_log(log_path, log_name, main):
    logger = logging.getLogger(main)
    log_file = os.path.join(log_path, log_name)
    if(os.path.exists(log_file)):
        names = log_name.split(".")
        files = os.listdir(log_path)
        count = 0
        for file in files:
            filenems = file.split(".")
            if(len(filenems) == 2 and names[0] in filenems[0] and names[1] == filenems[1]):
                count += 1
        log_file = os.path.join(log_path, names[0]+f"_{count}."+names[1])
    handlers = [logging.FileHandler(log_file, mode='a+'),
                logging.StreamHandler()]
    logging.basicConfig(
        format='[%(asctime)s] - %(message)s',
        datefmt='%Y/%m/%d %H:%M:%S',
        level=logging.INFO,
        handlers=handlers)
    logger.info("The log is saved in {}".format(os.path.abspath(log_file)))
    return logger

def evaluate(out, target):
    pred = out.data.max(dim= 1)[1]
    return pred.eq(target.data).cpu().sum()

def evaluate_sup(out, super_target, device):
    pred = out.data.max(dim= 1)[1]
    pred_sup = add_superclass_label(pred, device)
    return pred_sup.eq(super_target.data).cpu().sum()

def create_path(path):
    if not os.path.exists(path):
        os.makedirs(path)

def set_seed(seed= 0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministric = True