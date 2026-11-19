# main.py
import torch
import public
import torch.nn as nn
from torchvision import transforms
from dataloader import MyDataSet_single
import torchvision.utils as vutils
import os
import numpy as np
import cv2
import json
import time
import datetime
import matplotlib.pyplot as plt
from utils import del_files, dehaze_fog
from network_dr import derainig_cl
from loss_functions import PatchCriterion, Loss_boundary, BrightLoss, BrightnessPreserveLoss
from public import TVLoss, SmoothLoss
import torch.nn.functional as F
from utils import dehaze_fog, get_loss_xishu, plot_loss_curve, get_distance

def bilateral_filter_batch(tensor, d, sigma_color, sigma_space):
    batch_size, channels, height, width = tensor.shape
    result = torch.zeros_like(tensor)
    
    for b in range(batch_size):
        img = tensor[b].permute(1, 2, 0).cpu().numpy()  
        img = (img * 255).astype(np.uint8)  
        
        filtered = cv2.bilateralFilter(img, d, sigma_color, sigma_space)

        filtered_tensor = torch.from_numpy(filtered.astype(np.float32) / 255.0).permute(2, 0, 1)
        result[b] = filtered_tensor.to(tensor.device)
    
    return result

class GuidedFilter(nn.Module):
    def __init__(self, r=40, eps=1e-3):
        super(GuidedFilter, self).__init__()
        self.r = r
        self.eps = eps
        self.boxfilter = nn.AvgPool2d(kernel_size=2*self.r+1, stride=1, padding=self.r)

    def forward(self, x, y):
        if len(x.shape) == 3:
            x = x.unsqueeze(0)  
        if len(y.shape) == 3:
            y = y.unsqueeze(0)
        
        n_x, c_x, h_x, w_x = x.size()
        n_y, c_y, h_y, w_y = y.size()

        assert n_x == n_y
        assert c_x == 1 or c_y == 1 or c_x == c_y
        assert h_x == h_y and w_x == w_y

        N = self.boxfilter(torch.ones((1, 1, h_x, w_x), dtype=x.dtype, device=x.device))
        mean_x = self.boxfilter(x) / N
        mean_y = self.boxfilter(y) / N
        cov_xy = self.boxfilter(x * y) / N - mean_x * mean_y
        var_x = self.boxfilter(x * x) / N - mean_x * mean_x

        A = cov_xy / (var_x + self.eps)
        b = mean_y - A * mean_x

        mean_A = self.boxfilter(A) / N
        mean_b = self.boxfilter(b) / N

        output = mean_A * x + mean_b
        
        if len(x.shape) == 3:
            output = output.squeeze(0)
            
        return output

def remove_rain_screen_blend(J, R, eps=1e-6):
    return torch.div(J-R, (1-R).clamp(min=eps))

def main(config=None):

    if config is None:
        config = {
            'gpu_id': 0,
            'patch_number': 1024,
            'feature_dimension': 32,
            'train_samples_path': '/data5/tanxiao/YXZQ_Contrastive_Learning/ZS_Image_restoration/GitHub_Code1/Test_image/Deraining',
            'total_step': 400,
            'coefficients_preset': [0.9, 0.7, 0.5, 0.3, 0.1],
            'save_path': '/data5/tanxiao/YXZQ_Contrastive_Learning/ZS_Image_restoration/GitHub_Code1/Test_image/result/',
            'plot_mode': "average",
            'plots_dir': '/data5/tanxiao/YXZQ_Contrastive_Learning/ZS_Image_restoration/GitHub_Code1/Test_image/result/',
            'epoch': 7,
            'plot_show': False,
            'plot_loss': False,
            'use_bn_version': True,
            'temperature_param': 0.07,
            'use_guided_filter': False,
            'use_adaptive_A': False,
            'pre_processed_haze': False,
            'save_processed_haze': False,
            'perception_model_name': 'vgg19' #'clip_rn101', 'vgg19', 'resnet_101'
        }

    
    save_options = {
    'save_low_bound': True,
    'save_window_dehazed': False,
    'save_original': True,
    'save_samples': False,
    'save_transmission': False,
    'save_intermediate_dehazed': True,
    'save_final_only': True
}
    
    gpu_id = config['gpu_id']
    device = torch.device(gpu_id)
    torch.cuda.set_device(gpu_id)
    public.setup_seed(2023)
    
    train_samples_path = config['train_samples_path']
    data_transform = transforms.Compose([transforms.ToTensor(),])
    img = MyDataSet_single(train_samples_path, data_transform)
    imgLoader = torch.utils.data.DataLoader(img, batch_size=1, shuffle=True)
    
    patch_number = config['patch_number']
    feature_dimension = config['feature_dimension']
    
    vgg_layers = [2, 5, 9, 11]
    vgg_bn_layers = [5, 12, 19, 25, 32]
    clip_layers = [3, 5, 7]
    resnet_layers = [2, 4, 5, 6]
    
    total_step = config['total_step']
    coefficients_preset = config['coefficients_preset']
    
    save_path = config['save_path']
    plot_mode = config['plot_mode']
    plots_dir = config['plots_dir']
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    del_files(save_path)
    
    epoch = config['epoch']
    plot_show = config['plot_show']
    plot_loss = config['plot_loss']
    
    use_bn_version = config['use_bn_version']
    temperature_param = config['temperature_param']
    use_guided_filter = config['use_guided_filter']
    use_adaptive_A = config['use_adaptive_A']
    pre_processed_haze = config['pre_processed_haze']
    save_processed_haze = config['save_processed_haze']
    
    perception_model_name = config['perception_model_name']
    
    if perception_model_name == 'vgg19':
        if use_bn_version:
            layer_adopted = vgg_bn_layers
        else:
            layer_adopted = vgg_layers
    elif perception_model_name == 'clip_rn101':
        layer_adopted = clip_layers
    elif perception_model_name == 'resnet_101':
        layer_adopted = resnet_layers   
    else:
        raise ValueError('no such model_name')
    
    retrained = False
    
    time_now = time.localtime()
    Dict_params = {
        'Time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'patch_number': patch_number,
        'feature_dimension': feature_dimension,
        'trainging_samples_path': train_samples_path,
        'save_image_path': save_path,
        'interpolation_coefficients': coefficients_preset,
        'adopted_layers': layer_adopted,
        'trained_gpu': gpu_id,
        'total_step': total_step,
        'use_guided_filter': use_guided_filter,
        'use_adaptive_A': use_adaptive_A,
        'use_perception_model': perception_model_name,
        'temperature_param': temperature_param,
        'pre_processed_haze': pre_processed_haze,
        'use_bn_version': use_bn_version,
        'epoch': epoch,
        'save_low_bound': False,
    }
    Params = json.dumps(Dict_params, indent=2)
    print(Params)
    
    os.makedirs(save_path, exist_ok=True)
    f_write = open(save_path + '00_params.json', 'w')
    f_write.write(Params)
    f_write.close()
    if perception_model_name == 'clip_rn101':
        transforms_perception = transforms.Compose([
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
    elif perception_model_name == 'vgg19':
        transforms_perception = transforms.Compose([
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    elif perception_model_name == 'resnet_101':
        transforms_perception = transforms.Compose([
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])     
    else:
        raise ValueError('no such model_name')
    
    Loss_tv = TVLoss()
    Loss_sm = SmoothLoss().to(device)
    Loss_constrastive = PatchCriterion(T=temperature_param, eps_value=1e-8, alpha=1)
    Loss_l1 = torch.nn.L1Loss()
    Loss_bright = BrightnessPreserveLoss()
    
    loss_funcs = {
        'tv': Loss_tv,
        'smooth': Loss_sm,
        'contrastive': Loss_constrastive,
        'l1': Loss_l1,
        'bright': Loss_bright
    }

    
    save_low = True
    all_epochs_losses = [[] for _ in range(epoch)]
    
    for index, (haze, image_name) in enumerate(imgLoader, 0):
        if index > 50:
            continue
        image = haze.to(device)
        public.setup_seed(2023)
        

        R_chan = image[:,0:1]
        G_chan = image[:,1:2]
        B_chan = image[:,2:3]
        gray   = 0.2989*R_chan + 0.5870*G_chan + 0.1140*B_chan  # (1,1,H,W)


        L_win0 = 21

        # I_specified = F.avg_pool2d(0.4*image, kernel_size=L_win0, stride=1, padding=L_win0//2)
        # image_1 = torch.pow(image, 2.0)
        image_1 = torch.pow(1.00*image, 2.5)
        I_specified = image_1
        I_specified = bilateral_filter_batch(1.00*I_specified, d=L_win0*2, sigma_color=100, sigma_space=100)
        eps = 1e-6

        tmp = torch.div(image - I_specified, 1.0 - I_specified + eps)
        
        r_0, _ = torch.min(1.0*tmp, dim=1, keepdim=True)
        r_0 = torch.clamp(r_0 + 0.0, 0, 1.00)

        L_win = 5
        r_1 = F.max_pool2d(1.00*r_0,kernel_size=L_win,stride=1,padding=L_win//2)
        guided_filter = GuidedFilter(r=11, eps=0.1).to(device)
        r_smooth = guided_filter(gray, r_1)  
        derainig_low = remove_rain_screen_blend(image, r_0).to(device)
        

        if save_options.get('save_low_bound', False):
            file_name = os.path.splitext(image_name[0])[0] + '_low' + '.png'
            path_save_image = save_path + file_name
            vutils.save_image(derainig_low[0, :, :, :], path_save_image)

        if save_options.get('save_window_dehazed', False):
            dehaze_window = remove_rain_screen_blend(image, r_0.unsqueeze(1)).to(device)
            file_name = os.path.splitext(image_name[0])[0] + '_window' + '.png'
            path_save_image = save_path + file_name
            # vutils.save_image(dehaze_window[0, :, :, :], path_save_image)
            vutils.save_image(I_specified[0, :, :, :], path_save_image)

        if save_options.get('save_original', False):
            file_name = os.path.splitext(image_name[0])[0] + '_original' + '.png'
            path_save_image = save_path + file_name
            vutils.save_image(image[0, :, :, :], path_save_image)
        
        epoch_losses = derainig_cl(
            image, 
            derainig_low=derainig_low, 
            total_step=total_step, 
            layers=layer_adopted,
            coefficients_preset=coefficients_preset, 
            image_index=index,
            image_name=image_name[0], 
            plots_dir=plots_dir, 
            plot_mode=plot_mode,
            epoch=epoch,
            device=device,
            loss_funcs=loss_funcs,
            transforms_perception=transforms_perception,
            perception_model_name=perception_model_name,
            gpu_id=gpu_id,
            save_path=save_path,
            feature_dimension=feature_dimension,
            patch_number=patch_number,
            use_bn_version=use_bn_version,
            plot_loss=plot_loss,
            save_options=save_options, 
        )
        
        for epoch_idx, loss_values in enumerate(epoch_losses):
            if epoch_idx < len(all_epochs_losses):
                all_epochs_losses[epoch_idx].append(loss_values)
    
    if plot_mode == "average":
        for epoch_idx, all_images_losses in enumerate(all_epochs_losses):
            if all_images_losses: 
                plot_loss_curve(None, epoch_idx, save_dir=plots_dir, mode="average", 
                               all_images_losses=all_images_losses)

if __name__ == '__main__':
    main()