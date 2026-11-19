import torch
import public
from torchvision import transforms
from dataloader import MyDataSet_single       
import torchvision.utils as vutils
import numpy as np
import torch.nn.functional as F
from loss_functions import PatchCriterion, Loss_boundary
from tqdm import tqdm
import json
import time
import datetime
import cv2
from torch.optim import lr_scheduler
import os as os
import torch.nn as nn
import matplotlib.pyplot as plt
from bm3d import bm3d_rgb
import torch.fft as fft
from public import *

def dehaze_fog(I, t, A=None):
    """
    dehaze base on optical model
    I = J * t + A * (1 - t)
    """

    if A is None:
        A = 1
    return torch.div(I-A,t)+A

def lambda_rule(step):
            
            lr_l = min(max(step/50,0.01),1)
            return lr_l

def adaptive_t(t, k=None):
    """
    calculate the adaptive transmission in adding haze
    """

    t_new = k *((-1/k)*t).exp() + t -k *((-1/k)).exp()
    return t_new

def calculate_s(I):
    """
    calculate the saturation value
    """
    I_max = torch.max(I,dim=1,keepdim=True)[0]
    I_min = torch.min(I,dim=1,keepdim=True)[0]
    S_I = 1-I_min/(I_max+1e-5)
    return S_I

    
def del_files(path_file):
    ls = os.listdir(path_file)
    for i in ls:
        f_path = os.path.join(path_file, i)
        if os.path.isdir(f_path):
            del_files(f_path)
        else:
            os.remove(f_path)

def get_distance(tensor_1,tensor_2):
    distance = ((tensor_1-tensor_2).pow(2).sum(1)+1e-6).pow(0.5)
    return distance

def get_denoised(input,lighting,save_path,name,psd):
    enhanced_result = input
    denoised_result = bm3d_rgb(enhanced_result[0,:,:,:].permute(1,2,0).cpu().numpy(),sigma_psd=psd,colorspace='opp')
    denoised_result = torch.tensor(denoised_result,device=enhanced_result.device)
    fusion_result = enhanced_result*lighting + denoised_result.permute(2,0,1).clamp(0,1)*(1-lighting)
    path_save_image = save_path+name
    vutils.save_image(fusion_result,path_save_image)

def get_loss_xishu(loss_value):
    if len(loss_value)==1:
        return torch.ones_like(loss_value,device=loss_value.device)
    else:
        loss_value[1:] = loss_value.clone()[:-1]
        xishu = 1-(1/(1.5-0.2))*(loss_value.clamp(0.2,1.5)-0.2)
        xishu[0] = 1.0
        return xishu.detach()
    
def plot_loss_curve(loss_values, epoch, image_name=None, save_dir=None, mode="individual", all_images_losses=None):

    plt.figure(figsize=(10, 5))
    
    if mode == "individual":
        plt.plot(range(1, len(loss_values) + 1), loss_values, 'b-', linewidth=1.5)
        plt.title(f'Loss Curve - {os.path.splitext(image_name)[0]} - Epoch {epoch+1}')
        file_name = os.path.splitext(image_name)[0] + f'_epoch_{epoch+1}_loss.png'
    else:  # mode == "average"

        min_length = min(len(losses) for losses in all_images_losses)
        
        avg_losses = []
        for i in range(min_length):
            iteration_losses = [losses[i] for losses in all_images_losses]
            avg_losses.append(sum(iteration_losses) / len(iteration_losses))
        
        plt.plot(range(1, len(avg_losses) + 1), avg_losses, 'r-', linewidth=2.0)
        plt.title(f'Average Loss Curve (All Images) - Epoch {epoch+1}')
        file_name = f'average_loss_epoch_{epoch+1}.png'
    
    plt.xlabel('Iteration')
    plt.ylabel('Loss Value')
    plt.grid(True)
    
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, file_name)
    plt.savefig(save_path)
    plt.close()

def luminance_estimation(img):
    sigma_list = [15, 25, 55]
    illuminance = torch.zeros_like(img,device=img.device)
    for sigma in sigma_list:
        illuminance +=  gaussian_blur(img,sigma).clamp(0,1)
    L = illuminance / 3
    return L

class L_color(torch.nn.Module):
    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, x):
        mean_rgb = torch.mean(x,[2,3],keepdim=True)
        mr,mg, mb = torch.split(mean_rgb, 1, dim=1)
        Drg = torch.pow(mr-mg,2)
        Drb = torch.pow(mr-mb,2)
        Dgb = torch.pow(mb-mg,2)
        k = torch.pow(torch.pow(Drg,2) + torch.pow(Drb,2) + torch.pow(Dgb,2),0.5)
        return k
    
