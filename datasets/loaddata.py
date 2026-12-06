import os
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import csv
import json

_dataname_ = ['cifar10', 'cifar100', 'svhn', 'mnist', 'TinyImageNet200', 'nonliving26']



def get_transform(size=32, padding=4):
    train = transforms.Compose([
                transforms.RandomCrop(size= size, padding= padding),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor()])
    test = transforms.Compose([
                transforms.ToTensor()])
    trans_dict = {"train": train, "test": test}
    return trans_dict

def get_transform_Tiny(size=64, padding=4):
    train = transforms.Compose([
                transforms.RandomCrop(size= size, padding= padding),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor()])
    test = transforms.Compose([
                transforms.ToTensor()])
    trans_dict = {"train": train, "test": test}
    return trans_dict

## transforms.Normalize(([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))

class TinyImageNetVal(Dataset):

    def __init__(self, root, transform=None, class_to_idx=None):

        self.root = root
        self.transform = transform
        self.img_dir = os.path.join(root, 'val', 'images')
        ann_path = os.path.join(root, 'val', 'val_annotations.txt')

        if class_to_idx is None:
            raise ValueError("TinyImageNetVal requires class_to_idx from training set to ensure label alignment.")

        self.class_to_idx = class_to_idx

        fn2wnid = {}
        with open(ann_path, 'r') as f:
            for row in csv.reader(f, delimiter='\t'):
                # row: filename, wnid, x, y, w, h
                fn2wnid[row[0]] = row[1]

        self.samples = []
        for fn, wn in fn2wnid.items():
            p = os.path.join(self.img_dir, fn)
            if wn not in self.class_to_idx:
                continue
            self.samples.append((p, self.class_to_idx[wn]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(path) as img:
            img = img.convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, y


class Nonliving104(torchvision.datasets.ImageFolder):

    def __init__(self, root, wnids, transform=None, image_size=32):
        if len(wnids) != 104 or len(set(wnids)) != 104:
            raise ValueError("Nonliving-26 requires 104 distinct fine-grained classes.")
        self.fine_classes = tuple(sorted(wnids))
        self.resize = transforms.Resize((image_size, image_size))
        super().__init__(root=root, transform=transform)
        self.num_classes = 104

    def find_classes(self, directory):
        available = {name for name in os.listdir(directory)
                     if os.path.isdir(os.path.join(directory, name))}
        missing = sorted(set(self.fine_classes) - available)

        classes = list(self.fine_classes)
        return classes, {wnid: label for label, wnid in enumerate(classes)}

    def _find_classes(self, directory):
        return self.find_classes(directory)

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.resize(self.loader(path))
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def _nonliving104_classes(train_dir, breeds_info=None):

    folders = sorted(name for name in os.listdir(train_dir)
                     if os.path.isdir(os.path.join(train_dir, name)))
    if len(folders) == 104:
        return folders

    for filename in ('dataset_class_info.json', 'class_hierarchy.txt', 'node_names.txt'):
        path = os.path.join(breeds_info, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[Nonliving-26] hierarchy file not found: {path}")

    from robustness.tools.breeds_helpers import make_nonliving26
    _, subclass_splits, _ = make_nonliving26(breeds_info, split=None)
    subclass_ids = [class_id for group in subclass_splits[0] for class_id in group]
    if len(subclass_ids) != 104 or len(set(subclass_ids)) != 104:
        raise ValueError("[Nonliving-26] Expected 104 distinct fine-grained classes.")
    with open(os.path.join(breeds_info, 'dataset_class_info.json'), encoding='utf-8') as handle:
        id_to_wnid = {entry[0]: entry[1] for entry in json.load(handle)}
    return sorted(id_to_wnid[class_id] for class_id in subclass_ids)


class Data_loader(object):
    def __init__(self, dataname, log=None, train_transform= None, test_transform=None, dir="../../data/", data_root=None, breeds_info=None, image_size=32):
        self.dataname = dataname
        self.dir = os.path.join(dir, self.dataname)
        if dataname == 'nonliving26':
            if data_root is not None:
                self.dir = os.fspath(data_root)
            self.breeds_info = breeds_info
            self.image_size = image_size
        if dataname not in _dataname_:
            err = f"The dataset [ {dataname} ] doesn't exist! You can only use {_dataname_}. You can load other dataset by using your's dataloader class!"
            if(log):
                log.error(err)
            else:
                print(err)
            raise ValueError
        msg = f"The dataset : {dataname} is loaded in {os.path.abspath(self.dir)}"
        if(log):
            log.info(msg)
        else:
            print(msg)
        self.traindataset, self.testdataset = self._getdataset(train_transform= train_transform, test_transform= test_transform)

    def size(self):
        return len(self.traindataset), len(self.testdataset)


    def __call__(self, train_batchsize= 512, test_batchsize= 512, train_shuffle = True, test_shuffle = False):
        return self.getloader(train_batchsize= train_batchsize, test_batchsize= test_batchsize, train_shuffle= train_shuffle, test_shuffle= test_shuffle)

    def getloader(self, train_batchsize, test_batchsize, train_shuffle= True, test_shuffle= False):
        train_data_loader = self.gettrainloader(batch_size= train_batchsize, shuffle= train_shuffle)
        test_data_loader = self.gettestloader(batch_size= test_batchsize, shuffle= test_shuffle)
        return train_data_loader, test_data_loader

    def gettrainloader(self, batch_size, shuffle = True):
        dataloder = DataLoader(dataset= self.traindataset, batch_size= batch_size, shuffle= shuffle, num_workers= 3, pin_memory= True)
        return dataloder

    def gettestloader(self, batch_size, shuffle = False):
        dataloder = DataLoader(dataset= self.testdataset, batch_size= batch_size, shuffle= shuffle, num_workers= 3, pin_memory= True)
        return dataloder

    def _getdataset(self, train_transform, test_transform):
        """
        :param train_transform:
        :param test_transform:
        :return:
        """
        """ CIFAR10 """
        if self.dataname == _dataname_[0]:
            traindataset = torchvision.datasets.cifar.CIFAR10(root= "/.../.../.../", train= True, transform= train_transform, download= True)
            testdataset = torchvision.datasets.cifar.CIFAR10(root= "/.../.../.../", train= False, transform= test_transform, download= True)
        """ CIFAR100 """
        if self.dataname == _dataname_[1]:
            traindataset = torchvision.datasets.cifar.CIFAR100(root= "/.../.../.../", train= True, transform= train_transform, download= True)
            testdataset = torchvision.datasets.cifar.CIFAR100(root= "/.../.../.../", train= False, transform= test_transform, download= True)
        """ SVHN """
        if self.dataname == _dataname_[2]:
            traindataset = torchvision.datasets.svhn.SVHN(root= "/.../.../.../", split= "train", transform= train_transform, download= True)
            testdataset = torchvision.datasets.svhn.SVHN(root= "/.../.../.../", split= "test", transform= test_transform, download= True)
        """ MNIST """
        if self.dataname == _dataname_[3]:
            traindataset = torchvision.datasets.mnist.MNIST(root="/.../.../.../", train= True, transform= transforms.ToTensor(), download= True)
            testdataset = torchvision.datasets.mnist.MNIST(root="/.../.../.../", train= False, transform= transforms.ToTensor(), download= True)
        """" TinyImageNet200 """
        if self.dataname == _dataname_[4]:
            base_dir = "/.../.../.../"
            train_dir = os.path.join(base_dir, "train")
            val_dir = os.path.join(base_dir, "val")

            if not os.path.isdir(train_dir):
                raise FileNotFoundError(f"[Tiny-IN] train dir not found: {train_dir}")
            if not os.path.isdir(val_dir):
                raise FileNotFoundError(f"[Tiny-IN] val dir not found: {val_dir}")


            traindataset = torchvision.datasets.ImageFolder(root=train_dir, transform=train_transform)

            ann_path = os.path.join(val_dir, "val_annotations.txt")
            images_dir = os.path.join(val_dir, "images")

            if os.path.isdir(images_dir) and os.path.exists(ann_path):

                testdataset = TinyImageNetVal(root=base_dir, transform=test_transform,
                                              class_to_idx=traindataset.class_to_idx)
            else:

                testdataset = torchvision.datasets.ImageFolder(root=val_dir, transform=test_transform)

        if self.dataname == 'nonliving26':
            base_dir = "/.../.../.../"
            train_dir = os.path.join(base_dir, 'train')
            val_dir = os.path.join(base_dir, 'val')
            for partition_dir in (train_dir, val_dir):
                if not os.path.isdir(partition_dir):
                    raise FileNotFoundError(f"[Nonliving-26] data dir not found: {partition_dir}")
            wnids = _nonliving104_classes(train_dir, self.breeds_info)
            traindataset = Nonliving104(train_dir, wnids, transform=train_transform,
                                       image_size=self.image_size)
            testdataset = Nonliving104(val_dir, wnids, transform=test_transform,
                                      image_size=self.image_size)
        return traindataset, testdataset




