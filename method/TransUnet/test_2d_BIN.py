import torch
import torch.nn.functional as F
import numpy as np
import os, argparse
from scipy import misc
import cv2

from TransUnet import TransUnet
from utils.dataloader_ployp import test_dataset

import sys
import random

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
     
class Logger(object):
    def __init__(self, filename = "default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a") 
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        pass

if __name__ == '__main__':
    method_name = 'TransUnet'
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

    parser.add_argument('--train_save', type=str,
                        default='/home/Final/results/method/TransUnet_')

    parser.add_argument('--seed', type=int,
                        default=200, help='')

    parser.add_argument('--testsize', type=int, default=352, help='testing size')
    parser.add_argument('--pth_path', type=str, default= method_name+'.pth')

    opt = parser.parse_args()
    setup_seed(opt.seed)



    opt.train_save = opt.train_save + opt.dataset +"_"+ str(opt.augmentation)+"_"+\
                        str(opt.epoch)+"_"+str(opt.lr)+"_"+str(opt.wd)+"_"+\
                        str(opt.batchsize)+"_"+str(opt.img_size)+"_"+str(opt.clip)+"_"+str(opt.decay_rate)+"_"+str(opt.decay_epoch)+"_"+str(opt.seed)+"/"

    sys.stdout = Logger(opt.train_save+"test_result.txt")  
    print('**************************Start***************************')
    print(opt.train_save)

    opt.pth_path = opt.train_save + opt.pth_path


    if opt.dataset == "BUSBRA":
        test_path = "/home/Final/data/BUSBRA/"
        opt.num_classes = 1

    if opt.dataset == "hospital":
        test_path = "/home/Final/data/hospital/"
        opt.num_classes = 1

    if opt.dataset == "BUSI":
        test_path = "/home/Final/data/BUSI/"
        opt.num_classes = 1
    if opt.dataset == "DSB2018":
        test_path = "/home/Final/data/DSB2018/"
        opt.num_classes = 1
    if opt.dataset == "ISIC2017":
        test_path = "/home/Final/data/ISIC2017/"
        opt.num_classes = 1
    if opt.dataset == "ISIC2018":
        test_path = "/home/Final/data/ISIC2018/"
        opt.num_classes = 1
    if opt.dataset == "KvasirSEG":
        opt.train_path = "/home/Final/data/KvasirSEG/train"
        test_path = "/home/Final/data/KvasirSEG/"
        opt.num_classes = 1

    if opt.dataset == "EM":
        opt.train_path = "/home/Final/data/EM/train"
        test_path = "/home/Final/data/EM/"
        opt.num_classes = 1

    if opt.dataset == "JSRT":
        opt.train_path = "/home/Final/data/JSRT/train"
        test_path = "/home/Final/data/JSRT/"
        opt.num_classes = 1
    if opt.dataset == "chaos_CT":
        opt.train_path = "/home/Final/data/chaos_CT/train"
        test_path = "/home/Final/data/chaos_CT/"
        opt.num_classes = 1
    if opt.dataset == "CHASEDB1":
        opt.train_path = "/home/Final/data/CHASEDB1/train"
        test_path = "/home/Final/data/CHASEDB1/"
        opt.num_classes = 1
    if opt.dataset == "tnscui":
        opt.train_path = "/home/Final/data/tnscui/train"
        test_path = "/home/Final/data/tnscui/"
        opt.num_classes = 1
    if opt.dataset == "Glas":
        opt.train_path = "/home/Final/data/Glas/train"
        test_path = "/home/Final/data/Glas/"
        opt.num_classes = 1
    model = TransUnet(img_size=opt.img_size, num_classes=opt.num_classes)
    model.cuda()
    model.load_state_dict(torch.load(opt.pth_path))
    
    model.eval()
    
    for _data_name in ['test']:

        ##### put data_path here #####
        data_path = test_path + _data_name + "/"
        
        ##### save_path #####
        save_path = opt.train_save  + 'result_map/{}/'.format(_data_name)

        if not os.path.exists(save_path):
            os.makedirs(save_path)
        
        print('Evaluating ' + data_path)
        
        image_root = '{}image/'.format(data_path)
        gt_root = '{}mask/'.format(data_path)
        num1 = len(os.listdir(gt_root))
        test_loader = test_dataset(image_root, gt_root, 352)

        DSC = 0.0
        JACARD = 0.0
        preds = []
        gts = []
        for i in range(num1):
            image, gt, name = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda()
            
            res = model(image) # forward
            
            # eval Dice
            res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)

            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            
            ## cv2.imwrite(save_path+name, res*255)        
            
            input = np.where(res >= 0.5, 1, 0)
            target = np.where(np.array(gt) >= 0.5, 1, 0)
            
            preds.append(input)
            gts.append(gt)
            
            N = gt.shape
            smooth = 1
            input_flat = np.reshape(input, (-1))
            target_flat = np.reshape(target, (-1))
            intersection = (input_flat * target_flat)
            union = input_flat + target_flat - intersection
            
            jacard = ((np.sum(intersection)+smooth)/(np.sum(union)+smooth))
            jacard = '{:.4f}'.format(jacard)
            jacard = float(jacard)
            JACARD += jacard
            
            dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
            dice = '{:.4f}'.format(dice)
            dice = float(dice)
            DSC += dice
            
        
        print('Dice Score: ' + str(DSC/num1))
        print('Jacard Score: ' + str(JACARD/num1))
        
        print(_data_name, 'Finish!')
        print('*****************************************************\n')
