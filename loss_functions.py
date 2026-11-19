import torch
import torch.nn.functional as F

class PatchCriterion(torch.nn.Module):

    def __init__(self,  T, eps_value,alpha=1):
        super(PatchCriterion, self).__init__()
        self.T = T
        self.eps = eps_value
        self.alpha = alpha

    def forward(self, x):

        xx = x.view(4,-1,x.shape[1])

        neg_02 = torch.mm(xx[0,:],xx[2,:].permute(1,0)).div(self.T).exp()
        neg_31 = torch.mm(xx[3,:],xx[1,:].permute(1,0)).div(self.T).exp()

        pos_01 = torch.mm(xx[0,:],xx[1,:].permute(1,0)).div(self.T).exp()
        pos_32 = torch.mm(xx[3,:],xx[2,:].permute(1,0)).div(self.T).exp()

        neg_sum_02 = neg_02.sum(1)
        neg_sum_31 = neg_31.sum(1)

        pos_sample_01 = pos_01.diag()
        pos_sample_32 = pos_32.diag()

        logsum_1 = torch.div(self.alpha*pos_sample_01,self.alpha*pos_sample_01+neg_sum_31+self.eps)
        logsum_2 = torch.div(self.alpha*pos_sample_32,self.alpha*pos_sample_32+neg_sum_02+self.eps)

        loss = - ((logsum_1+self.eps).log() + (logsum_2+self.eps).log()).mean() / 2
        return loss

def gram_matrix(tensor):
    n,d, h, w = tensor.size()
    tensor = tensor.view(n, d, h*w)
    gram = torch.matmul(tensor, tensor.permute(0,2,1))
    return gram

def Loss_gram(input):
    matrix = torch.mm(input,input.t())
    loss = 4 -matrix[2,0] -matrix[3,1] + matrix[2,1] + matrix[3,0]
    return loss

    
def Loss_boundary(current, b1, b2):
    b_cat = torch.cat([b1.unsqueeze(0), b2.unsqueeze(0)], dim=0)
    b_min = torch.min(b_cat,dim=0)[0]
    b_max = torch.max(b_cat,dim=0)[0]

    distance = abs(current-b_min.detach()) + abs(current-b_max.detach()) -(b_max.detach()-b_min.detach())
    return distance.mean()


class BrightLoss(torch.nn.Module):
    def __init__(self):
       super(BrightLoss, self).__init__()
    def forward(self, illum_en, gamma=0.6):
       loss = torch.mean(torch.abs(illum_en-gamma))# + F.mse_loss(self.downsample(illum_en), illum_gamma)
       return loss

class BrightnessPreserveLoss(torch.nn.Module):
    def __init__(self):
        super(BrightnessPreserveLoss, self).__init__()
        
    def forward(self, dehazed, original):
        dehazed_brightness = dehazed.mean(dim=1, keepdim=True)
        original_brightness = original.mean(dim=1, keepdim=True)
        
        return F.l1_loss(dehazed_brightness, original_brightness)

class Noise_loss(torch.nn.Module):
    def __init__(self):
        super(Noise_loss, self).__init__()
    def forward(self, illumination, noise):
        weight_illu = illumination
        weight_illu.detach()
        loss = weight_illu*noise
        return torch.norm(loss, 2)
    

def gradient(img):
    height = img.size(2)
    width = img.size(3)
    gradient_h = (img[:,:,2:,:]-img[:,:,:height-2,:]).abs()
    gradient_w = (img[:, :, :, 2:] - img[:, :, :, :width-2]).abs()
    gradient_h = F.pad(gradient_h, [0, 0, 1, 1], 'replicate')
    gradient_w = F.pad(gradient_w, [1, 1, 0, 0], 'replicate')
    gradient2_h = (img[:,:,4:,:]-img[:,:,:height-4,:]).abs()
    gradient2_w = (img[:, :, :, 4:] - img[:, :, :, :width-4]).abs()
    gradient2_h = F.pad(gradient2_h, [0, 0, 2, 2], 'replicate')
    gradient2_w = F.pad(gradient2_w, [2, 2, 0, 0], 'replicate')
    return gradient_h*gradient2_h, gradient_w*gradient2_w

def normalize01(img):
    minv = img.min()
    maxv = img.max()
    return (img-minv)/(maxv-minv)

class Reflectance_Smooth_Loss(torch.nn.Module):
    def __init__(self, reffac=1.0):
        super(Reflectance_Smooth_Loss, self).__init__()
        self.reffac = reffac
        
    def forward(self, image, illumination, reflectance):
        gray_tensor = 0.299*image[0,0,:,:] + 0.587*image[0,1,:,:] + 0.114*image[0,2,:,:]
        
        gradient_gray_h, gradient_gray_w = gradient(gray_tensor.unsqueeze(0).unsqueeze(0))
        gradient_reflect_h, gradient_reflect_w = gradient(reflectance)
        
        weight = 1/(illumination*gradient_gray_h*gradient_gray_w+0.0001)
        weight = normalize01(weight)
        weight.detach()
        
        loss_h = weight * gradient_reflect_h
        loss_w = weight * gradient_reflect_w
        
        refrence_reflect = image/illumination
        refrence_reflect.detach()
        
        return loss_h.sum() + loss_w.sum() + self.reffac*torch.norm(refrence_reflect - reflectance, 1)

