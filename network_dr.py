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

def remove_rain_screen_blend(J, R, eps=1e-6):
    return torch.div(J-R, (1-R).clamp(min=eps))

def derainig_cl(image, derainig_low=None, layers=[2, 5, 7, 9], total_step=500, coefficients_preset=[0.4, 0.2, 0.1],
              retrained=False, image_index=0, image_name=None, plots_dir=None, 
              plot_mode="individual", epoch=5, device=None, loss_funcs=None, transforms_perception=None, 
              perception_model_name=None, gpu_id=0, save_path=None, feature_dimension=32, 
              patch_number=1024, use_bn_version=True, plot_loss=False, save_options=None):

    if save_options is None:
        save_options = {
            'save_samples': False,
            'save_transmission': False,
            'save_intermediate_dehazed': False,
            'save_final_only': True
        }

    layer_adopted = layers
    image_rain = (image.detach()-0.5)/0.5
    rain_original = image_rain.clone()
    rain_original_min = rain_original.min(dim=1, keepdim=True)[0]
    derainig_low = (derainig_low.detach()-0.5)/0.5
    all_epoch_losses = []
    
    interpolation_coefficients = torch.tensor(coefficients_preset, device=image_rain.device)
    len_inter = len(interpolation_coefficients)
    
    image_order_1 = torch.linspace(1, len_inter, steps=len_inter).unsqueeze(1)-1
    image_order_2 = image_order_1 + len_inter
    image_order = torch.cat((image_order_1, image_order_2), dim=1).flatten(0).long()
    
    loss_record_list = []
    
    Loss_constrastive = loss_funcs['contrastive']
    Loss_tv = loss_funcs['tv']
    Loss_sm = loss_funcs['smooth']
    Loss_l1 = loss_funcs['l1']
    Loss_bright = loss_funcs['bright']
    
    for number in range(epoch):
        epoch_loss_values = []

        if number >= 1:
            with torch.no_grad():
                update_scale = 0.2
                image_rain = remove_rain_screen_blend(image_rain, (r-0.4).clamp(0, 0.99))
                # image_rain = remove_rain_screen_blend(image_rain, r.clamp(0, 0.99))
        
        pbar = tqdm(total=total_step, desc='Train', colour='cyan')

        if number == 0:
            Deraining_r = public.UnetTransGenerator(input_nc=3, output_nc=1, ngf=16).to(device)
            Deraining_r = public.init_net(Deraining_r, gpu_ids=[gpu_id])
            Deraining_r.train()

            Sample_embed = public.Feature_embedding(feature_dimension=feature_dimension, patch_number=patch_number,
                layers=layer_adopted, model_name=perception_model_name, gpu_id=gpu_id, 
                use_bn_version=use_bn_version, retrained=retrained)

        shape = image.shape    
        step_initial = 0

        for step in range(total_step):
            if number == 0 and (step == 0):
                optimizer_gen = torch.optim.Adam([
                {'params': Deraining_r.parameters()},
                {'params': filter(lambda p: p.requires_grad, Sample_embed.parameters())},
                ], lr=0.0001, betas=(0.5, 0.99), eps=1e-08, weight_decay=0, amsgrad=False)

            r = torch.clamp(Deraining_r(image_rain), min=0.01, max=0.99)

            if step < step_initial:
                loss = Loss_l1(r, t_window)
            else:
                image_dehaze = remove_rain_screen_blend(image_rain, r)

                image_mid_1 = (torch.mm(interpolation_coefficients.unsqueeze(1), image_rain.flatten(1))+
                            torch.mm(1-interpolation_coefficients.unsqueeze(1), image_dehaze.flatten(1))).view(len_inter, 3, shape[2], shape[3])

                image_mid_2 = (torch.mm(interpolation_coefficients.unsqueeze(1), derainig_low.flatten(1))+
                            torch.mm(1-interpolation_coefficients.unsqueeze(1), image_dehaze.flatten(1))).view(len_inter, 3, shape[2], shape[3])

                images_mid = torch.cat((image_mid_1, image_mid_2), dim=0)
                images_samples = torch.cat((image_rain, derainig_low, images_mid[image_order, :]), dim=0)
                    
                images_samples_normilized = transforms_perception((images_samples/2+0.5).clamp(0, 1))
                images_samples_normilized = F.interpolate(images_samples_normilized, size=(224, 224), mode='bilinear', align_corners=True)
                if perception_model_name == 'clip_rn101':
                    images_samples_normilized = images_samples_normilized.type(torch.float16)
                    
                sample_embeddings = Sample_embed(images_samples_normilized)

                loss_contrastive = torch.zeros(len(interpolation_coefficients), device=image_rain.device)
                feature_total = torch.cat(sample_embeddings, dim=1)
                for index in range(len(interpolation_coefficients)):
                    feature_index = torch.cat([feature_total[0, :, :].detach(), 
                                             feature_total[(2+2*index):(4+2*index), :, :].flatten(0, 1), 
                                             feature_total[1, :, :].detach()], dim=0)
                    loss_contrastive[index] = Loss_constrastive(feature_index)

                gray_rain_low = 0.2989 * derainig_low[:, 0, :, :] + 0.5870 * derainig_low[:, 1, :, :] + 0.1140 * derainig_low[:, 2, :, :]
                gray_rain_low = gray_rain_low.unsqueeze(1) 
                gray_derain = 0.2989 * image_dehaze[:, 0, :, :] + 0.5870 * image_dehaze[:, 1, :, :] + 0.1140 * image_dehaze[:, 2, :, :]
                gray_derain = gray_derain.unsqueeze(1) 

                loss_brightness = Loss_bright(image_dehaze, image_rain)

                loss_boundary = Loss_boundary(image_dehaze, b1=image_rain, b2=derainig_low)
                loss_smooth = 0.1*Loss_tv(image_dehaze) + 2.0*Loss_sm(image_dehaze, derainig_low)
                loss_smooth_gray = 0.1*Loss_tv(image_dehaze) + 2.0*Loss_sm(gray_derain, gray_rain_low)
                
                loss = 1.0*loss_contrastive.mean() + 1.0*loss_boundary + 1.0*loss_smooth + 0.0*loss_brightness
                
                loss_record_list.append(loss_contrastive.mean().item())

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

        print('loss: %0.3f transmission_mean: %0.3f' % (loss_contrastive.mean().item(), r.mean()))
        print(loss_contrastive)

        if save_options.get('save_samples', False):
                file_name = os.path.splitext(image_name)[0] + '_sample.png'
                path_save_image = save_path + file_name
                vutils.save_image(images_samples/2+0.5, path_save_image, nrow=4)

        if save_options.get('save_transmission', False):
                file_name =os.path.splitext(image_name)[0] + '_r_' + str(number) + '.png'
                path_save_image = save_path + file_name
                t_save = (255*r[0,:].detach()).cpu().numpy().transpose(1,2,0).astype(np.uint8)
                t_save = cv2.applyColorMap(t_save, cv2.COLORMAP_JET)
                t_save = torch.tensor(t_save).permute(2,0,1).div(255.0)
                vutils.save_image(t_save[[2,1,0],:,:], path_save_image)

        if save_options.get('save_intermediate_dehazed', False):
                file_name = os.path.splitext(image_name)[0] + '_derain_' + str(number) + '.png'
                path_save_image = save_path + file_name
                vutils.save_image(image_dehaze[0,:,:,:]/2+0.5, path_save_image)

        if save_options.get('save_final_only', True) and number == epoch-1:
            file_name = os.path.splitext(image_name)[0] + '.png'
            path_save_image = save_path + file_name
            vutils.save_image(image_dehaze[0,:,:,:]/2+0.5, path_save_image)
        elif not save_options.get('save_final_only', True):
            file_name = os.path.splitext(image_name)[0] + f'_epoch_{number}.png'
            path_save_image = save_path + file_name
            vutils.save_image(image_dehaze[0,:,:,:]/2+0.5, path_save_image)

    if plot_loss:
        plt.figure(figsize=(10, 5))
        plt.plot(loss_record_list, label="constrative_loss")
        plt.show()

    return all_epoch_losses