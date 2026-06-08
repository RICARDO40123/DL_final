import os
import sys
import numpy as np
import argparse
from datetime import datetime
import logging

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.modules.loss import CrossEntropyLoss

import matplotlib.pyplot as plt

import random

from utils.dataloader import get_loader, test_dataset
from TransUnet import TransUnet
from utils.utils import clip_gradient, adjust_lr, AvgMeter

def get_metrics(pred, mask):
    pred = (pred > 0.5).float()
    pred_positives = pred.sum(dim=(2, 3))
    mask_positives = mask.sum(dim=(2, 3))
    inter = (pred * mask).sum(dim=(2, 3))
    union = pred_positives + mask_positives
    dice = (2 * inter) / (union + 1e-6)
    iou = inter / (union - inter + 1e-6)
    acc = (pred == mask).float().mean(dim=(2, 3))
    recall = inter / (mask_positives + 1e-6)
    precision = inter / (pred_positives + 1e-6)
    f2 = (5 * inter) / (4 * mask_positives + pred_positives + 1e-6)
    mae = (torch.abs(pred - mask)).mean(dim=(2, 3))

    return dice, iou, acc, recall, precision, f2, mae

def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def test(model, path, dataset):
    data_path = os.path.join(path, dataset)
    image_root = '{}/image/'.format(data_path)
    gt_root = '{}/mask/'.format(data_path)
    model.eval()
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, opt.img_size)
    DICE = 0.0
    IOU = 0.0
    ACC = 0.0
    RECALL = 0.0
    PRECISION = 0.0
    F2 = 0.0
    MAE = 0.0
    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = torch.tensor(np.asarray(gt) > 0).cuda()
        image = image.cuda()
        res = model(image) # forward
        res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False) # additive aggregation and upsampling
        res = res.sigmoid().data.squeeze() # apply sigmoid aggregation for binary segmentation
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        res = res > 0.5

        dice, iou, acc, recall, precision, f2, mae = get_metrics(res.unsqueeze(0).unsqueeze(0).int(), gt.unsqueeze(0).unsqueeze(0).int())

        DICE = DICE + dice
        IOU = IOU + iou
        ACC = ACC + acc
        RECALL = RECALL + recall
        PRECISION = PRECISION + precision
        F2 = F2 + f2
        MAE = MAE + mae

    return DICE / num1, IOU / num1, ACC / num1, RECALL / num1, PRECISION / num1, F2 / num1, MAE / num1, num1


def train(train_loader, model, optimizer, epoch, test_path, model_name = 'TransUnet'):
    model.train()
    global best
    size_rates = [0.75, 1, 1.25] 
    loss_record = AvgMeter()
    for i, pack in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            # ---- data prepare ----
            images, gts = pack
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()
            # ---- rescale ----
            trainsize = int(round(opt.img_size * rate / 32) * 32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
            
            # ---- forward ----
            P1 = model(images)
            
            # ---- loss function ----
            loss = structure_loss(P1, gts)
            
            # ---- backward ----
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()
            # ---- recording loss ----
            if rate == 1:
                loss_record.update(loss.data, opt.batchsize)
                
        # ---- train visualization ----

        if i % 20 == 0 or i == total_step:
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' loss: {:0.4f}]'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_record.show()))
    # save model 
    save_path = (opt.train_save)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), save_path + '' + model_name + '-last.pth')
    # choose the best model

   
    if (epoch + 1) % 1 == 0:

        for dataset in ['val']:
            dataset_DICE, dataset_IOU, dataset_ACC, dataset_RECALL, dataset_PRECISION, dataset_F2, dataset_MAE, dataset_num = test(model, test_path, dataset)

        print('Validation dice: {:0.4f}'.format(dataset_DICE.item()),
              ' iou: {:0.4f}'.format(dataset_IOU.item()),
              ' acc: {:0.4f}'.format(dataset_ACC.item()),
              ' recall: {:0.4f}'.format(dataset_RECALL.item()),
              ' precision: {:0.4f}'.format(dataset_PRECISION.item()),
              ' f2: {:0.4f}'.format(dataset_F2.item()),
              ' mae: {:0.4f}'.format(dataset_MAE.item()))

        meandice = dataset_DICE.item()
        if meandice > best:
            print('##################### Dice score improved from {} to {}'.format(best, meandice))
            best = meandice
            torch.save(model.state_dict(), save_path + '' + model_name + '.pth')
            torch.save(model.state_dict(), save_path +str(epoch)+ '' + model_name + '-best.pth')



class Logger(object):
    def __init__(self, filename = "default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a") 
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        pass

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    ##################model_name###
    ##########################
    model_name = 'TransUnet'
    ###############################################
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str,
                        default='dsb', help='dataset')

    parser.add_argument('--epoch', type=int,
                        default=100, help='epoch number')

    parser.add_argument('--lr', type=float,
                        default=1e-4, help='learning rate')

    parser.add_argument('--wd', type=float,
                        default=1e-4, help='weight decay')

    parser.add_argument('--optimizer', type=str,
                        default='AdamW', help='choosing optimizer AdamW or SGD')

    parser.add_argument('--augmentation',
                        default="Aug", help='choose to do random flip rotation')

    parser.add_argument('--batchsize', type=int,
                        default=16, help='training batch size')

    parser.add_argument('--img_size', type=int,
                        default=352, help='training dataset size')

    parser.add_argument('--clip', type=float,
                        default=0.5, help='gradient clipping margin')

    parser.add_argument('--decay_rate', type=float,
                        default=0.1, help='decay rate of learning rate')

    parser.add_argument('--decay_epoch', type=int,
                        default=200, help='every n epochs decay learning rate')

    parser.add_argument('--train_path', type=str,
                        default='',
                        help='path to train dataset')

    parser.add_argument('--test_path', type=str,
                        default='',
                        help='path to test dataset')

    parser.add_argument('--train_save', type=str,
                        default='/home/Final/results/method/TransUnet_')

    parser.add_argument('--seed', type=int,
                        default=200, help='')

    opt = parser.parse_args()

    setup_seed(opt.seed)

    if opt.dataset == "BUSBRA":
        opt.train_path = "/home/Final/data/BUSBRA/train"
        opt.test_path = "/home/Final/data/BUSBRA/"
        opt.num_classes = 1

    if opt.dataset == "DSB2018":
        opt.train_path = "/home/Final/data/DSB2018/train"
        opt.test_path = "/home/Final/data/DSB2018/"
        opt.num_classes = 1

    if opt.dataset == "ISIC2018":
        opt.train_path = "/home/Final/data/ISIC2018/train"
        opt.test_path = "/home/Final/data/ISIC2018/"
        opt.num_classes = 1
    if opt.dataset == "KvasirSEG":
        opt.train_path = "/home/Final/data/KvasirSEG/train"
        opt.test_path = "/home/Final/data/KvasirSEG/"
        opt.num_classes = 1
    if opt.dataset == "hospital":
        opt.train_path = "/home/Final/data/hospital/train"
        opt.test_path = "/home/Final/data/hospital/"
        opt.num_classes = 1

    if opt.dataset == "BUSI":
        opt.train_path = "/home/Final/data/BUSI/train"
        opt.test_path = "/home/Final/data/BUSI/"
        opt.num_classes = 1

    if opt.dataset == "ISIC2017":
        opt.train_path = "/home/Final/data/ISIC2017/train"
        opt.test_path = "/home/Final/data/ISIC2017/"
        opt.num_classes = 1

    if opt.dataset == "EM":
        opt.train_path = "/home/Final/data/EM/train"
        opt.test_path = "/home/Final/data/EM/"
        opt.num_classes = 1
    if opt.dataset == "JSRT":
        opt.train_path = "/home/Final/data/JSRT/train"
        opt.test_path = "/home/Final/data/JSRT/"
        opt.num_classes = 1
    if opt.dataset == "chaos_CT":
        opt.train_path = "/home/Final/data/chaos_CT/train"
        opt.test_path = "/home/Final/data/chaos_CT/"
        opt.num_classes = 1
    if opt.dataset == "CHASEDB1":
        opt.train_path = "/home/Final/data/CHASEDB1/train"
        opt.test_path = "/home/Final/data/CHASEDB1/"
        opt.num_classes = 1
    if opt.dataset == "tnscui":
        opt.train_path = "/home/Final/data/tnscui/train"
        opt.test_path = "/home/Final/data/tnscui/"
        opt.num_classes = 1
    if opt.dataset == "Glas":
        opt.train_path = "/home/Final/data/Glas/train"
        opt.test_path = "/home/Final/data/Glas/"
        opt.num_classes = 1
    opt.train_save = opt.train_save + opt.dataset +"_"+ str(opt.augmentation)+"_"+\
                        str(opt.epoch)+"_"+str(opt.lr)+"_"+str(opt.wd)+"_"+\
                        str(opt.batchsize)+"_"+str(opt.img_size)+"_"+str(opt.clip)+"_"+str(opt.decay_rate)+"_"+str(opt.decay_epoch)+"_"+str(opt.seed)+"/"

    if not(os.path.exists(opt.train_save)):
        os.makedirs(opt.train_save)
    

    sys.stdout = Logger(opt.train_save+"log.txt")  

    print(opt)


    model = TransUnet(img_size=opt.img_size, num_classes=opt.num_classes)
    model.cuda()
	
    best = 0
    
    params = model.parameters()

    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=opt.wd)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=opt.wd, momentum=0.9)

    print(optimizer)
    image_root = '{}/image/'.format(opt.train_path)
    gt_root = '{}/mask/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.img_size,
                              augmentation=opt.augmentation)
    total_step = len(train_loader)

    print("#" * 20, "Start Training", "#" * 20)

    for epoch in range(1, opt.epoch):
        adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        train(train_loader, model, optimizer, epoch, opt.test_path, model_name = model_name)
    
