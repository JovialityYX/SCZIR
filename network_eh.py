# dehaze_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from loss_functions import PatchCriterion, Loss_boundary
import public
from utils import dehaze_fog, get_loss_xishu, plot_loss_curve, get_distance
import cv2

class Generator_t(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.param = nn.parameter.Parameter(torch.randn(shape))
        self.pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.conv = nn.Conv2d(kernel_size=5, in_channels=1, out_channels=1, stride=1, padding=2)
        self.act = nn.Tanh()

    def forward(self, input):
        t = self.act(self.conv((self.pool(self.param))))
        return (t+1)/2

def enhance_cl(image_original, image_extreme = None, layers=[2, 5, 7, 9], total_step=500, coefficients_preset=[0.4, 0.2, 0.1],
              lighting_extreme =None, retrained=False, image_index=0, image_name=None, plots_dir=None, 
              plot_mode="individual", epoch=5, device=None, loss_funcs=None, transforms_perception=None, 
              perception_model_name=None, gpu_id=0, save_path=None, feature_dimension=32, 
              patch_number=1024, use_bn_version=True, plot_loss=False, save_options=None):

    if save_options is None:
        save_options = {
            'save_samples': False,
            'save_intermediate_dehazed': False,
            'save_final_only': True
        }

    shape = image_original.shape
    device = image_original.device
    image_degraded = image_original.clone()
    lighting_degraded = torch.ones_like(lighting_extreme,device=device)

    interpolation_coefficients = torch.tensor(coefficients_preset,device = device).detach()
    len_inter = len(interpolation_coefficients)
    image_order_1 = torch.linspace(1,len_inter,steps=len_inter).unsqueeze(1)-1
    image_order_2 = image_order_1 + len_inter
    image_order = torch.cat((image_order_1,image_order_2),dim=1).flatten(0).long()

    all_epoch_losses = []
    loss_record_list = []
    
    Loss_constrastive = loss_funcs['contrastive']
    Loss_tv = loss_funcs['tv']
    Loss_sm = loss_funcs['smooth']
    Loss_l1 = loss_funcs['l1']
    for number in range(epoch):
        epoch_loss_values = []

        if number==1:
                total_step = total_step//2


        if number >=1:

            with torch.no_grad():
                

                lighting_degraded = (lighting_estimated+0.3).clamp(max=1)
                lighting_extreme = lighting_extreme/lighting_degraded
                image_degraded = torch.div(image_degraded,lighting_degraded).detach().clamp(0,1)  

    
        pbar = tqdm(total=total_step, desc='Train',colour='cyan')

        if number == 0:
            Restore_t = public.UnetTransGenerator(input_nc=3,output_nc=1,ngf=16).to(device)
            Restore_t = public.init_net(Restore_t,gpu_ids=[gpu_id])
            Restore_t.train()
            step_initial = 0

            Sample_embed = public.Feature_embedding(feature_dimension=feature_dimension,patch_number=patch_number,\
                layers=layers,model_name=perception_model_name,gpu_id = gpu_id,use_bn_version=use_bn_version,retrained=retrained)
        
            
        for step in range(total_step):
            lighting_estimated = Restore_t((image_degraded-0.5)/0.5).clamp(0.01,1)
            image_restored = torch.div(image_degraded,lighting_estimated)


            lighting_mid_1 = (torch.mm(interpolation_coefficients.unsqueeze(1),lighting_degraded.flatten(1).detach())+
                            torch.mm(1-interpolation_coefficients.unsqueeze(1),lighting_estimated.flatten(1))).view(len_inter,1,shape[2],shape[3])

            lighting_mid_2 = (torch.mm(interpolation_coefficients.unsqueeze(1),lighting_extreme.flatten(1).detach())+
                            torch.mm(1-interpolation_coefficients.unsqueeze(1),lighting_estimated.flatten(1))).view(len_inter,1,shape[2],shape[3])

            images_mid = torch.div(image_degraded, torch.cat((lighting_mid_1,lighting_mid_2),dim=0))
            images_samples = torch.cat((image_degraded,image_extreme,images_mid[image_order,:]),dim=0)
                
            images_samples_normilized = transforms_perception(images_samples)
            images_samples_normilized = F.interpolate(images_samples_normilized, size=(224,224), mode='bilinear', align_corners=True)
            if perception_model_name == 'clip_rn101':
                images_samples_normilized = images_samples_normilized.type(torch.float16)

            sample_embeddings = Sample_embed(images_samples_normilized)

            loss_contrastive = torch.zeros(len(interpolation_coefficients),device= device)


            
            feature_total = torch.cat(sample_embeddings,dim=1)
            for index in range(len_inter):
                feature_index = torch.cat([feature_total[0,:,:].detach(),feature_total[(2+2*index):(4+2*index),:,:].flatten(0,1),feature_total[1,:,:].detach()],dim=0)
                loss_contrastive[index] = Loss_constrastive(feature_index)

            loss_boundary = Loss_boundary(image_restored, b1=image_degraded, b2=image_extreme)

            loss_smooth = Loss_sm(image_restored,image_original) + 0.0*Loss_tv(lighting_estimated)
            loss = loss_contrastive.mean()  + loss_boundary + 1*loss_smooth

            if  number == 0 & step == 0:
                optimizer_gen = torch.optim.Adam([
                {'params': Restore_t.parameters()},
                {'params':filter(lambda p: p.requires_grad,Sample_embed.parameters())},
                ], lr=0.0002, betas=(0.5, 0.99), eps=1e-08, weight_decay=0, amsgrad=False)


            if step >= step_initial:
                epoch_loss_values.append(loss.item())

            loss.backward()
            optimizer_gen.step()
            optimizer_gen.zero_grad()

            pbar.update(1)


        pbar.close()

        all_epoch_losses.append(epoch_loss_values)

        if plot_mode == "individual" and plots_dir is not None and image_name is not None:
            plot_loss_curve(epoch_loss_values, number, image_name, plots_dir, mode="individual")

        print('Loss_contrastive: %0.3f; loss_bounadry: %0.3f' %(loss_contrastive.mean().item(), loss_boundary.item()))
        print(loss_contrastive)

        if save_options.get('save_samples', False):
                file_name = os.path.splitext(image_name)[0] + '_'+str(number)+ '_sample.png'
                path_save_image = save_path + file_name
                vutils.save_image(images_samples.clamp(0,1),path_save_image,nrow=4)

        if save_options.get('save_intermediate_dehazed', False):
                file_name = os.path.splitext(image_name)[0] + '_enhancement_' + str(number) + '.png'
                path_save_image = save_path + file_name
                vutils.save_image(image_restored[0,:,:,:],path_save_image)

        if save_options.get('save_final_only', True) and number == epoch-1:
            file_name = os.path.splitext(image_name)[0] + '.png'
            path_save_image = save_path + file_name
            vutils.save_image(image_restored[0,:,:,:].clamp(0,1),path_save_image)
        elif not save_options.get('save_final_only', True):
            file_name = os.path.splitext(image_name)[0] + f'_epoch_{number}.png'
            path_save_image = save_path + file_name
            vutils.save_image(image_restored[0,:,:,:].clamp(0,1),path_save_image)

    if plot_loss:
        plt.figure(figsize=(10, 5))
        plt.plot(loss_record_list, label="constrative_loss")
        plt.show()

    return all_epoch_losses, image_restored, lighting_estimated