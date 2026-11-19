import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
from torch.nn import init
import numpy as np
from torchvision import models
import random
import clip
from torchvision.models import resnet101, ResNet101_Weights,vgg19, VGG19_Weights,vgg19_bn,VGG19_BN_Weights
from loss_functions import gram_matrix
import os
from torchvision import transforms

class Gray_world(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        

    def forward(self,input):
        r,g, b = input.split(1,dim=1)

        output = (abs(r-b) + abs(b-g)+ abs(g-r))/3
        
        return output.mean()


def gaussian_blur(input_tensor, sigma):


    kernel_size = int(2 * 4 * sigma + 1)  
    padding = (kernel_size - 1) // 2 
    kernel = torch.exp(-0.5 * (torch.arange(kernel_size) - (kernel_size - 1) / 2)**2 / sigma**2)
    kernel = kernel / torch.sum(kernel)  


    padded_tensor = F.pad(input_tensor, (padding, padding, padding, padding), mode='reflect')
    c_dim = input_tensor.shape[1]

    blurred_tensor = F.conv2d(padded_tensor, kernel.view(1, 1, kernel_size, 1).cuda().repeat(c_dim,1,1,1), groups=c_dim)
    blurred_tensor = F.conv2d(blurred_tensor, kernel.view(1, 1, 1,kernel_size).cuda().repeat(c_dim,1,1,1), groups=c_dim)

    return blurred_tensor

def gradient_loss(x: torch.Tensor, direction: str):
     kernels = {
    "x": torch.FloatTensor([[0, 0], [-1, 1]]),
    "y": torch.FloatTensor([[0, -1], [0, 1]]),
     }
     kernel = kernels[direction]
     kernel = kernel.view(1, 1, 2, 2).to(x.device)
     return torch.abs(F.conv2d(x, kernel, stride=1, padding=1))  


def smooth_loss_single(I: torch.Tensor, R: torch.Tensor):

    Ix = gradient_loss(I, "x")
    Iy = gradient_loss(I, "y")
    Rx = F.avg_pool2d(gradient_loss(R, "x"), kernel_size=3, stride=1, padding=1)
    Ry = F.avg_pool2d(gradient_loss(R, "y"), kernel_size=3, stride=1, padding=1)
    return torch.mean(Ix * torch.exp(-10 * Rx) + Iy * torch.exp(-10 * Ry))


def smooth_loss(I: torch.Tensor, R: torch.Tensor):
#    R = F.interpolate(R, size=I.shape[-2:], mode="bilinear")
#  R is the guidance image
   N, C, H, W = I.shape
   if C == 1:
      return smooth_loss_single(I, R.mean(dim=1, keepdim=True))
   else:
      return smooth_loss_single(I.view(N * C, 1, H, W), R.view(N * C, 1, H, W))



class SmoothLoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.name = "SmoothLoss"

    def forward(self, x, y):

       return smooth_loss(x, y)
   
class EMA():
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}




def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed) 

def del_files(path_file):
    ls = os.listdir(path_file)
    for i in ls:
        f_path = os.path.join(path_file, i)
        if os.path.isdir(f_path):
            del_files(f_path)
        else:
            os.remove(f_path)

class TVLoss(torch.nn.Module):
    '''
    Define Total Variance Loss for images
    which is used for smoothness regularization
    '''

    def __init__(self):
        super(TVLoss, self).__init__()

    def __call__(self, input):

        origin = input[:, :, :-1, :-1]
        right = input[:, :, :-1, 1:]
        down = input[:, :, 1:, :-1]

        tv = torch.mean(torch.abs(origin-right)) + torch.mean(torch.abs(origin-down))
        return tv * 0.5

def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights.

    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.

    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """
    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    # print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2

    Return an initialized network.
    """
    if len(gpu_ids) > 0:
        assert(torch.cuda.is_available())
        net.to(gpu_ids[0])
        # net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    init_weights(net, init_type, init_gain=init_gain)
    return net

class ResnetGenerator(nn.Module):
    """Resnet-based generator that consists of Resnet blocks between a few downsampling/upsampling operations.

    We adapt Torch code and idea from Justin Johnson's neural style transfer project(https://github.com/jcjohnson/fast-neural-style)
    """

    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False, n_blocks=6, padding_type='reflect',use_bias=False):
        """Construct a Resnet-based generator

        Parameters:
            input_nc (int)      -- the number of channels in input images
            output_nc (int)     -- the number of channels in output images
            ngf (int)           -- the number of filters in the last conv layer
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers
            n_blocks (int)      -- the number of ResNet blocks
            padding_type (str)  -- the name of padding layer in conv layers: reflect | replicate | zero
        """
        assert(n_blocks >= 0)
        super(ResnetGenerator, self).__init__()

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]

        n_downsampling = 2
        for i in range(n_downsampling):  # add downsampling layers
            mult = 2 ** i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True)]

        mult = 2 ** n_downsampling
        for i in range(n_blocks):       # add ResNet blocks

            model += [ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout, use_bias=use_bias)]

        for i in range(n_downsampling):  # add upsampling layers
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                         kernel_size=3, stride=2,
                                         padding=1, output_padding=1,
                                         bias=use_bias),
                      norm_layer(int(ngf * mult / 2)),
                      nn.ReLU(True)]
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, input, layers=[], encode_only=False):
        if -1 in layers:
            layers.append(len(self.model))
        if len(layers) > 0:
            feat = input
            feats = []
            for layer_id, layer in enumerate(self.model):
                # print(layer_id, layer)
                feat = layer(feat)
                if layer_id in layers:
                    # print("%d: adding the output of %s %d" % (layer_id, layer.__class__.__name__, feat.size(1)))
                    feats.append(feat)
                else:
                    # print("%d: skipping %s %d" % (layer_id, layer.__class__.__name__, feat.size(1)))
                    pass
                if layer_id == layers[-1] and encode_only:
                    # print('encoder only return features')
                    return feats  # return intermediate features alone; stop in the last layers

            return feat, feats  # return both output and intermediate features
        else:
            """Standard forward"""
            fake = self.model(input)
            return fake

class ResnetBlock(nn.Module):
    """Define a Resnet block"""

    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        """Initialize the Resnet block

        A resnet block is a conv block with skip connections
        We construct a conv block with build_conv_block function,
        and implement skip connections in <forward> function.
        Original Resnet paper: https://arxiv.org/pdf/1512.03385.pdf
        """
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        """Construct a convolutional block.

        Parameters:
            dim (int)           -- the number of channels in the conv layer.
            padding_type (str)  -- the name of padding layer: reflect | replicate | zero
            norm_layer          -- normalization layer
            use_dropout (bool)  -- if use dropout layers.
            use_bias (bool)     -- if the conv layer uses bias or not

        Returns a conv block (with a conv layer, a normalization layer, and a non-linearity layer (ReLU))
        """
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim), nn.ReLU(True)]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        """Forward function (with skip connections)"""
        out = x + self.conv_block(x)  # add skip connections
        return out   

class get_atmosphere_dcp(nn.Module):
    def __init__(self,width=15,bili=0.001):
        super(get_atmosphere_dcp,self).__init__()
        self.width =width
        self.bili = bili
        self.maxpool = nn.MaxPool2d(kernel_size=width,stride=1)
    
    def get_dark_channel(self,x):
        x = torch.min(x, dim=1, keepdim=True)[0]
        x = F.pad(x, (self.width//2, self.width//2,self.width//2, self.width//2), mode='constant', value=1)
        x = -(self.maxpool(-x))
        return x
    def forward(self,x):
        # intensity_image = 0.2989 * x[:,0,:,:] + 0.5870 * x[:,1,:,:] + 0.1140 * x[:,2,:,:]
        # print(intensity_image)
        dark_channel = self.get_dark_channel(x)
        searchidx = torch.argsort(dark_channel.view(x.shape[0],-1), dim=1, descending=True)[:,:int(x.shape[2]*x.shape[3]*self.bili)]
        # searchidx = torch.argsort(dark_channel.view(x.shape[0],-1), dim=1, descending=True)[:,0]
        # print(searchidx)
        x_reshape = x.view(x.shape[0],3,-1)
        searched = torch.gather(x_reshape,dim=2,index=searchidx.unsqueeze(1).repeat(1,3,1))

        # intensity_idx = torch.argsort(torch.gather(intensity_image.view(x.shape[0],-1),dim=1,index=searchidx),dim=1,descending=True)[:,0:10]
        # A_final_pixel = torch.mean(searched,dim=2,keepdim=True)

        A_final_pixel = torch.mean(searched,dim=2,keepdim=True)
        
        # intensity_idx = torch.argsort(torch.gather(intensity_image.view(x.shape[0],-1),dim=1,index=searchidx),dim=1,descending=True)[:,0] 
        # A_final_pixel = torch.gather(searched,dim=2,index = intensity_idx.unsqueeze(1).unsqueeze(1).repeat(1,3,1))
        
        map_A = A_final_pixel.unsqueeze(3).repeat(1,1,x.shape[2],x.shape[3])

        return map_A    

class UnetTransGenerator(nn.Module):
    """Create a Unet-based generator"""

    def __init__(self, input_nc, output_nc, num_downs=5, ngf=6, norm_layer=nn.InstanceNorm2d, use_dropout=False):
        """Construct a Unet generator
        Parameters:
            input_nc (int)  -- the number of channels in input images
            output_nc (int) -- the number of channels in output images
            num_downs (int) -- the number of downsamplings in UNet. For example, # if |num_downs| == 7,
                                image of size 128x128 will become of size 1x1 # at the bottleneck
            ngf (int)       -- the number of filters in the last conv layer
            norm_layer      -- normalization layer

        We construct the U-Net from the innermost layer to the outermost layer.
        It is a recursive process.
        """
        super(UnetTransGenerator, self).__init__()
        # construct unet structure
        unet_block = UnetAlignedSkipBlock(ngf * 8, ngf * 8, input_nc=None, submodule=None, norm_layer=norm_layer, innermost=True)  # add the innermost layer
        # for i in range(num_downs - 5):          # add intermediate layers with ngf * 8 filters
        #     unet_block = UnetAlignedSkipBlock(ngf * 8, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer, use_dropout=use_dropout)
        # # gradually reduce the number of filters from ngf * 8 to ngf
        unet_block = UnetAlignedSkipBlock(ngf * 6, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetAlignedSkipBlock(ngf * 4, ngf * 6, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetAlignedSkipBlock(ngf*2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer)
        self.model = UnetAlignedSkipBlock(output_nc, ngf*2, input_nc=input_nc, submodule=unet_block, outermost=True, norm_layer=norm_layer)  # add the outermost layer
        
        # self.guided_filter = GuidedFilter(r=r, eps=eps)

    def forward(self, x, use_guidedfilter=False):
        
        trans_raw = (self.model(x) + 1) / 2 # transmission ranges [0,1]
    
        return trans_raw

# for trans refination
class UnetAlignedSkipBlock(nn.Module):
    """Defines the Unet submodule with skip connection.
        X -------------------identity----------------------
        |-- downsampling -- |submodule| -- upsampling --|
    """

    def __init__(self, outer_nc, inner_nc, input_nc=None,
                 submodule=None, outermost=False, innermost=False, norm_layer=nn.InstanceNorm2d, use_dropout=False,use_bias = True):
        """Construct a Unet submodule with skip connections.

        Parameters:
            outer_nc (int) -- the number of filters in the outer conv layer
            inner_nc (int) -- the number of filters in the inner conv layer
            input_nc (int) -- the number of channels in input images/features
            submodule (UnetAlignedSkipBlock) -- previously defined submodules
            outermost (bool)    -- if this module is the outermost module
            innermost (bool)    -- if this module is the innermost module
            norm_layer          -- normalization layer
            user_dropout (bool) -- if use dropout layers.
        """
        super(UnetAlignedSkipBlock, self).__init__()
        self.outermost = outermost
        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4,
                             stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc,
                                        kernel_size=4, stride=2,
                                        padding=1, bias=use_bias)
            upmean = nn.MaxPool2d(kernel_size=3,stride=1,padding=1)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv,upmean, upnorm]

            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:   # add skip connections
            y = self.model(x)
            # print(x.shape, y.shape)
            if x.shape != y.shape:
                y = F.interpolate(y, size=x.shape[2:4], mode='nearest')
            return torch.cat([x, y], 1)

# class Densenet201(torch.nn.Module):
#         def __init__(self, requires_grad=False,layers=[3,5,7,9]):
#             super(Densenet201, self).__init__()
            
#             self.layer_id = layers
#             self.pretrained_model = models.densenet201(pretrained=True).features
#             if not requires_grad:
#                 for param in self.pretrained_model.parameters():
#                     param.requires_grad = False

#         def forward(self, input):
#             feature = input
#             output = []
#             for layer_id, layer_model in enumerate(self.pretrained_model):
#                 feature = layer_model(feature)
#                 if layer_id in self.layer_id:
#                     output.append(feature)
#                 if layer_id == self.layer_id[-1]:
#                     return output
#             return output
    
# class Unet_densenet201(torch.nn.Module):
#     def __init__(self,use_bias = True):
#         super(Unet_densenet201, self).__init__()

#         self.densenet201 = Densenet201().to(0)
        
#         self.up4 = init_net(torch.nn.Sequential(*[torch.nn.ConvTranspose2d(896, 256,
#                                         kernel_size=4, stride=2,
#                                         padding=1, bias=use_bias),nn.InstanceNorm2d(256),nn.LeakyReLU(0.2, True)]), gpu_ids=[0])
#         self.up3 = init_net(torch.nn.Sequential(*[torch.nn.ConvTranspose2d(512, 128,
#                                         kernel_size=4, stride=2,
#                                         padding=1, bias=use_bias),nn.InstanceNorm2d(128),nn.LeakyReLU(0.2, True)]), gpu_ids=[0])
#         self.up2 = init_net(torch.nn.Sequential(*[torch.nn.ConvTranspose2d(256, 64,
#                                         kernel_size=4, stride=2,
#                                         padding=1, bias=use_bias),nn.InstanceNorm2d(64),nn.LeakyReLU(0.2, True)]), gpu_ids=[0])
#         self.up1 = init_net(torch.nn.Sequential(*[torch.nn.ConvTranspose2d(128, 64,
#                                         kernel_size=4, stride=4,
#                                         padding=2, bias=use_bias),nn.InstanceNorm2d(64),nn.LeakyReLU(0.2, True)]), gpu_ids=[0])
#         self.conv0 = init_net(torch.nn.Sequential(*[torch.nn.Conv2d(67, 1,
#                                         kernel_size=5, stride=1,
#                                         padding=2, bias=use_bias),nn.Tanh()]), gpu_ids=[0])
        
#     def forward(self, input):
#         features = self.densenet201(input)
#         feature = self.up4(features[3])
#         if feature.shape != features[2].shape:
#                 feature = F.interpolate(feature, size=features[2].shape[2:4], mode='nearest')
#         feature = self.up3(torch.cat((feature,features[2]),dim=1))
#         if feature.shape != features[1].shape:
#                 feature = F.interpolate(feature, size=features[1].shape[2:4], mode='nearest')
#         feature = self.up2(torch.cat((feature,features[1]),dim=1))
#         if feature.shape != features[0].shape:
#                 feature = F.interpolate(feature, size=features[0].shape[2:4], mode='nearest')
#         feature = self.up1(torch.cat((feature,features[0]),dim=1))
#         if feature.shape != input.shape:
#                 feature = F.interpolate(feature, size=input.shape[2:4], mode='nearest')
#         output = self.conv0(torch.cat((feature,input),dim=1))
#         output = (output+1)/2
#         return output



# class Vgg19(torch.nn.Module):
#     def __init__(self, requires_grad=False,layers=[3,8,15]):
#         super(Vgg19, self).__init__()
        
#         self.layer_id = layers
#         self.pretrained_model = models.vgg19(pretrained=True).features
#         if not requires_grad:
#             for param in self.pretrained_model.parameters():
#                 param.requires_grad = False

#     def forward(self, input):
#         feature = input
#         output = []
#         for layer_id, layer_model in enumerate(self.pretrained_model):
#             feature = layer_model(feature)
#             if layer_id in self.layer_id:
#                 output.append(feature)
#             if layer_id == self.layer_id[-1]:
#                 return output
#         return output

class Generator_frozen(torch.nn.Module):
    def __init__(self,inner_dim,up_scale=4) -> None:
        super().__init__()
        self.up_scale = up_scale
        for up_index in range(self.up_scale):
            # __init__(self,input_nc,output_nc,kernel_size=5,use_relu=True,use_conv=True,use_norm=True, norm='IN', use_bias=False, pool_size=0) -> None:
            setattr(self, "up_block_%d" % up_index,upsample(inner_dim//(2**up_index), inner_dim//(2**(up_index+1)),pool_size=3) )
        self.conv_out = last_block(input_nc=inner_dim//(2**(up_index+1)), output_nc = 1)

    def forward(self,input):
        for up_index in range(self.up_scale):
            module = getattr(self,"up_block_%d" % up_index)
            input = module(input)
        output = self.conv_out(input)
        return output

        




class Vgg19(torch.nn.Module):
        def __init__(self, requires_grad=False,layers=[5,12,19,25,32,38],use_bn_version=True,retrained=False):
            super(Vgg19, self).__init__()
            
            self.layer_id = layers
            if use_bn_version:
                pretrained_model = vgg19_bn(weights=VGG19_BN_Weights.DEFAULT)
      
            else:
                pretrained_model = vgg19(weights=VGG19_Weights.DEFAULT)

                if retrained:
                    # checkpoint = torch.load('/data5/LPyang/Code/vision-main/references/classification/Re_trained/model_63.pth',map_location="cpu")
                    checkpoint = torch.load('/data5/LPyang/0.1/model_89.pth',map_location="cpu")
                    pretrained_model.load_state_dict(checkpoint['model'])
                    print('retrained_model')
            
            pretrained_model.eval()
            self.pretrained_model = pretrained_model.features
            if not requires_grad:
                for param in self.pretrained_model.parameters():
                    param.requires_grad = False

        def forward(self, input):
            feature = input
            output = []
            for layer_id, layer_model in enumerate(self.pretrained_model):
                # feature_saved = feature
                feature = layer_model(feature)
                if layer_id in self.layer_id:
                    output.append(feature)
                if layer_id == self.layer_id[-1]:
                    return output
            return output
        
class Vgg19_with_Projector(torch.nn.Module):
    def __init__(self, requires_grad=False, layers=[5,12,19,25,32,38], 
                 use_bn_version=True, retrained=False, feature_dim=512):

        super(Vgg19_with_Projector, self).__init__()
        
        self.layer_id = layers
        if use_bn_version:
            pretrained_model = vgg19_bn(weights=VGG19_BN_Weights.DEFAULT)
        else:
            pretrained_model = vgg19(weights=VGG19_Weights.DEFAULT)

            if retrained:
                checkpoint = torch.load('/data5/LPyang/0.1/model_89.pth', map_location="cpu")
                pretrained_model.load_state_dict(checkpoint['model'])
                print('retrained_model')
        
        pretrained_model.eval()

        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.pretrained_model = pretrained_model.features
        if not requires_grad:
            for param in self.pretrained_model.parameters():
                param.requires_grad = False
        

        self.projector = nn.Sequential(
            nn.Flatten(),  
            nn.Linear(feature_dim * 7 * 7, 2048), 
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, feature_dim),
            nn.BatchNorm1d(feature_dim)
        )
        

        self.projectors = nn.ModuleDict()
        

        vgg_layer_channels = {
            5: 64,    # relu1_2
            12: 128,  # relu2_2
            19: 256,  # relu3_2
            25: 256,  # relu4_2
            32: 512,  # relu5_2
            38: 512   # relu5_4
        }
        
        for layer in layers:
            in_channels = vgg_layer_channels[layer]

            self.projectors[str(layer)] = nn.Sequential(
                nn.LazyLinear(2048),
                nn.BatchNorm1d(2048),
                nn.ReLU(inplace=True),
                nn.Linear(2048, 512), 
                nn.BatchNorm1d(512)
            )

    def forward(self, input):
        features = []
        feature = input
        

        for layer_id, layer_model in enumerate(self.pretrained_model):
            feature = layer_model(feature)
            if layer_id in self.layer_id:
                features.append((layer_id, feature))
            if layer_id == self.layer_id[-1]:
                break
        

        projected_features = []
        for layer_id, feat in features:

            batch_size = feat.size(0)
            feat_flat = feat.view(batch_size, -1)
            
            projector = self.projectors[str(layer_id)]
            
            projected_feat = projector(feat_flat)
            
            projected_features.append(projected_feat)
        
        return projected_features

class upsample(nn.Module):
    def __init__(self,input_nc,output_nc,kernel_size=5,use_relu=True,use_conv=True,use_norm=True, norm='IN', use_bias=False, pool_size=0) -> None:
        super(upsample,self).__init__()
        padding_size = 1

        model = []
        if use_relu:
            model += [nn.ReLU()]
        if pool_size>0:
            model += [nn.AvgPool2d(kernel_size=pool_size,stride=1,padding=pool_size//2)]
        if use_conv:
            model += [nn.ConvTranspose2d(input_nc,output_nc,kernel_size=kernel_size,stride=2,padding=padding_size,bias=use_bias)]     
        if use_norm :
            if norm == 'BN':
                  model += [nn.BatchNorm2d(output_nc)]
            elif norm == 'IN' :
                model += [nn.InstanceNorm2d(output_nc,affine=False)]
            else:
                raise NotImplementedError('normalization layer [%s] is not found' % norm)
        
        self.model = nn.Sequential(*model)
    def forward(self,x):
        x= self.model(x)
        return x 

class last_block(nn.Module):
    def __init__(self,input_nc,output_nc=1) -> None:
        super(last_block,self).__init__()

        model = []
        model += [nn.ReLU()]    
        # model += [nn.MaxPool2d(kernel_size=3,stride=1,padding=1)]
        model += [nn.Conv2d(input_nc,output_nc,kernel_size=7, stride=1, padding=3, bias = False)]     
        model += [nn.Tanh()]
        self.model = nn.Sequential(*model)
   
    def forward(self,x):
        x= (self.model(x)+1)/2
        return x 

class Transmission_estimator(torch.nn.Module): 
    def __init__(self,layers =[6, 13, 26, 39,52],output_nc = 1):
        super(Transmission_estimator,self).__init__()
        # dimList = [64, 128, 256, 512]
        self.encoder = Vgg19(layers=layers)
        self.up_1 = upsample(input_nc=512,output_nc=256)
        self.up_2 = upsample(input_nc=512+256,output_nc=256)
        self.up_3 = upsample(input_nc=256+256,output_nc=256)
        self.up_4 = upsample(input_nc=256+128,output_nc=128)
        self.up_5 = upsample(input_nc=128+64,output_nc=64)
        self.block = last_block(input_nc=64, output_nc = output_nc)
        self.transform = transforms.Compose([ transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),])

    def forward(self,x):
        x = self.transform(x/2+0.5)
        features = self.encoder(x)

        result_1 = self.up_1(features[4])
        result_1 = F.interpolate(result_1, size=features[3].shape[2:4], mode='nearest')

        result_2 = self.up_2(torch.cat((features[3],result_1),dim=1))
        result_2 = F.interpolate(result_2, size=features[2].shape[2:4], mode='nearest')

        result_3 = self.up_3(torch.cat((features[2],result_2),dim=1))
        result_3 = F.interpolate(result_3, size=features[1].shape[2:4], mode='nearest')

        result_4 = self.up_4(torch.cat((features[1],result_3),dim=1))
        result_4 = F.interpolate(result_4, size=features[0].shape[2:4], mode='nearest')

        result_5 = self.up_5(torch.cat((features[0],result_4),dim=1))
        result_5 = F.interpolate(result_5, size=x.shape[2:4], mode='nearest')
        
        result_final = self.block(result_5)
        return result_final

# class Pretrained_tnet(torch.nn.Module):
#         def __init__(self,layers = [1,3,5,7],gpu_id = 1) -> None:
#             super(Pretrained_tnet,self).__init__()
            
#             self.layers = layers
#             self.model = Unet(use_bias = True,norm='IN').to(gpu_id)
#             self.model.load_state_dict(torch.load('/data3/LPyang/Code_TCM/0.05gan_current_dehaze_t.pt',map_location=torch.device('cuda')))
#             self.model.eval()
#             for param in self.model.parameters():
#                         param.requires_grad = False

#         def forward(self, input):
            
#             x1 = self.model.down_1(input)
#             x2 = self.model.down_2(x1)
#             x3 = self.model.down_3(x2)
#             x4 = self.model.down_4(x3)
#             x5 = self.model.down_5(x4)
#             x6 = self.model.down_6(x5)
#             x7 = self.model.down_7(x6)

#             return [x3,x5,x7]



class Clip_RN101(torch.nn.Module):
        def __init__(self, requires_grad=False,layers=[1,3,5,6]):
            super(Clip_RN101, self).__init__()
            
            self.layer_id = layers
            #model, _ = clip.load('RN101',)
            model, _ = clip.load('RN101', download_root='/home/tanxiao/.cache/torch/hub/clip/')
            conv_block_1 = nn.Sequential(*[model.visual.conv1,model.visual.bn1,model.visual.relu1])
            conv_block_2 = nn.Sequential(*[model.visual.conv2,model.visual.bn2,model.visual.relu2])
            conv_block_3 = nn.Sequential(*[model.visual.conv3,model.visual.bn3,model.visual.relu3])
            self.pretrained_model = nn.Sequential(*[conv_block_1,conv_block_2,conv_block_3,model.visual.avgpool,\
                model.visual.layer1,model.visual.layer2,model.visual.layer3,model.visual.layer4,model.visual.attnpool])
                
            self.pretrained_model.eval()
            if not requires_grad:
                for param in self.pretrained_model.parameters():
                    param.requires_grad = False

        def forward(self, input):
            feature = input
            output = []
            for layer_id, layer_model in enumerate(self.pretrained_model):
                feature = layer_model(feature)
                if layer_id in self.layer_id:
                    output.append(feature)
                if layer_id == self.layer_id[-1]:
                    return output
            return output
    
class Resnet101_v2(torch.nn.Module):
        def __init__(self, requires_grad=False,layers=[2,4,5,6],gpu_id=0):
            super(Resnet101_v2, self).__init__()
            
            self.layer_id = layers
            model = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2)
            self.model = model._modules

            if not requires_grad:
                for _, layer_name in enumerate(self.model):
                    self.model[layer_name].eval().to(gpu_id)
                    for param in self.model[layer_name].parameters():
                        param.requires_grad = False 

        def forward(self, input):
            feature = input
            output = []
            for layer_id, layer_name in enumerate(self.model):
                layer_model = self.model[layer_name]

                # if layer_id +1 == len(self.model):
                #     feature = torch.flatten(feature,1)

                feature = layer_model(feature)
                if layer_id in self.layer_id:
                    output.append(feature)
                if layer_id == self.layer_id[-1]:
                    return output
            return output


class Feature_embedding(nn.Module):
    """Defines a PatchGAN discriminator"""

    def __init__(self, patch_number=128, feature_dimension=32,layers=[3,8,15],model_name='vgg19',gpu_id=0,use_bn_version=True,retrained = False ):
        """Construct a PatchGAN discriminator

        Parameters:
            input_nc (int)  -- the number of channels in input images
            ndf (int)       -- the number of filters in the last conv layer
            n_layers (int)  -- the number of conv layers in the discriminator
            norm_layer      -- normalization layer
        """
        super(Feature_embedding, self).__init__()
       
        self.patch_number = patch_number
        self.feat_dimen = feature_dimension
        self.gpu_id = gpu_id

        if model_name == 'vgg19':
            self.model = Vgg19(layers=layers,use_bn_version=use_bn_version,retrained = retrained).to(gpu_id)
        elif model_name == 'clip_rn101':
            self.model = Clip_RN101(layers=layers).to(gpu_id)
        elif model_name == 'resnet_101':
            self.model = Resnet101_v2(layers=layers,gpu_id=gpu_id)
        # elif model_name == 'pretrained_tnet':
        #     self.model = Pretrained_tnet(layers = layers,gpu_id = gpu_id)
        else:
            raise ValueError('no such model_name')

        self.mlp_init = False
        self.model_name = model_name
    
    def Create_mlp(self,features):
        for mlp_id, feature in enumerate(features):

            mlp = nn.Sequential(*[nn.Linear(feature.shape[1], self.feat_dimen), nn.LeakyReLU(0.2, True), nn.Linear(self.feat_dimen, self.feat_dimen)])
            mlp = init_net(mlp, gpu_ids=[self.gpu_id])
            setattr(self, 'mlp_%d' % mlp_id, mlp)

        self.mlp_init = True
    
    def Create_gram_mlp(self,features):
        for mlp_id, feature in enumerate(features):

            mlp = nn.Sequential(*[nn.Linear(feature.shape[1]**2, self.feat_dimen), nn.LeakyReLU(0.2, True), nn.Linear(self.feat_dimen, self.feat_dimen)])
            mlp = init_net(mlp, gpu_ids=[self.gpu_id])
            setattr(self, 'gram_%d' % mlp_id, mlp)
        

    def forward(self, input, use_gram = False, print_paras=False,return_all=False):

        features = self.model(input)

        if self.mlp_init==False:
            self.Create_mlp(features)
        # """Standard forward."""
            if use_gram:
                self.Create_gram_mlp(features)

        
        Outputs = []
        Grams = []
        for mlp_id, feature in enumerate(features):
            batch_size = feature.shape[0]
            if self.model_name == 'clip_rn101':
                feature = feature.type(torch.float32)
            
            if not return_all:
                # if feature.shape[2]*feature.shape[3]<1024:
                # feature_1 =  F.interpolate(feature, size=(4,4), mode='bilinear', align_corners=True)
                # feature_2 =  F.interpolate(feature, size=(8,8), mode='bilinear', align_corners=True)
                # feature_1_reshape = feature_1.permute(0, 2, 3, 1).flatten(1, 2)
                # feature_2_reshape = feature_2.permute(0, 2, 3, 1).flatten(1, 2)

                feature_reshape = feature.permute(0, 2, 3, 1).flatten(1, 2)
                # feature_reshape = torch.cat([feature_1_reshape,feature_2_reshape],dim=1)

                patch_id = np.random.permutation(feature_reshape.shape[1])
                patch_id = torch.tensor(patch_id[:int(min(self.patch_number, patch_id.shape[0]))] , dtype=torch.long, device=feature.device)
                patch_sample = feature_reshape[:, patch_id, :].flatten(0, 1)
            else:
                patch_sample = feature.permute(0, 2, 3, 1).flatten(1, 2).flatten(0,1)
            
            mlp = getattr(self, 'mlp_%d' % mlp_id)

            if print_paras:
                for module in mlp.modules():
                    if isinstance(module,nn.Linear):
                        print(module.weight)
                        print(module.bias)

            patch_sample_embedding = mlp(patch_sample)
            output = F.normalize(patch_sample_embedding, p=2.0, dim=1, eps=1e-12)

            Outputs.append(output.reshape([batch_size,-1,output.shape[-1]]))

            if use_gram:
                feature_gram = gram_matrix(feature)
                mlp = getattr(self, 'gram_%d' % mlp_id)
                feature_gram_mlp = mlp(feature_gram.flatten(1))
                feature_gram_final = F.normalize(feature_gram_mlp, p=2.0, dim=1, eps=1e-12)
                Grams.append(feature_gram_final)
        
        if use_gram:
            return Outputs, Grams

        return Outputs

class Feature_embedding_with_projector(nn.Module):
    def __init__(self, feature_dimension=32, patch_number=1024, layers=[2,5,7,9], 
                 model_name=None, gpu_id=0, use_bn_version=True, retrained=False):
        super().__init__()
        
        self.vgg = Vgg19_with_Projector(
            requires_grad=False,
            layers=layers,
            use_bn_version=use_bn_version,
            retrained=retrained
        )
        
        self.adapter = nn.Sequential(
            nn.Linear(512, feature_dimension),
            nn.BatchNorm1d(feature_dimension),
            nn.ReLU()
        )
        
        self.feature_dimension = feature_dimension
        self.patch_number = patch_number

    def forward(self, x):
        vgg_features = self.vgg(x)
        
        output_features = []
        for feat in vgg_features:
            adapted_feat = self.adapter(feat)
            
            batch_size = adapted_feat.size(0)
            adapted_feat = adapted_feat.unsqueeze(1).expand(batch_size, self.patch_number, -1)
            
            output_features.append(adapted_feat)
        
        return output_features

# class downsample(nn.Module):
#     def __init__(self,input_nc,output_nc,kernel_size=4,use_relu=False, use_conv=True,use_norm=True,norm='IN',use_bias=False) -> None:
#         super(downsample,self).__init__()
#         padding_size = 1

#         model = []
#         if use_relu:
#             model += [nn.LeakyReLU(0.2,True)]
#         if use_conv:
#             model += [nn.Conv2d(input_nc,output_nc,kernel_size=kernel_size,stride=2,padding=padding_size,bias=use_bias)]
#         if use_norm:
#             if norm == 'BN':
#                     model += [nn.BatchNorm2d(output_nc)]
#             elif norm == 'IN' :
#                 model += [nn.InstanceNorm2d(output_nc,affine=False)]
#             else:
#                 raise NotImplementedError('normalization layer [%s] is not found' % norm)

#         self.model = nn.Sequential(*model)
 
#     def forward(self,x):
#         x = self.model(x)
#         return x

# class upsample(nn.Module):
#     def __init__(self,input_nc,output_nc,kernel_size=4,use_relu=True,use_conv=True,use_norm=True, norm='IN', use_bias=False,) -> None:
#         super(upsample,self).__init__()
#         padding_size = 1

#         model = []
#         if use_relu:
#             model += [nn.ReLU()]
#         if use_conv:
#             model += [nn.ConvTranspose2d(input_nc,output_nc,kernel_size=kernel_size,stride=2,padding=padding_size,bias=use_bias)]     
#         if use_norm :
#             if norm == 'BN':
#                   model += [nn.BatchNorm2d(output_nc)]
#             elif norm == 'IN' :
#                 model += [nn.InstanceNorm2d(output_nc,affine=False)]
#             else:
#                 raise NotImplementedError('normalization layer [%s] is not found' % norm)

#         self.model = nn.Sequential(*model)
   
#     def forward(self,x):
#         x= self.model(x)
#         return x 
# class Unet(nn.Module):
#     def __init__(self,input_nc=3,output_nc=1,inn_nc=64, norm='IN', use_bias=False) -> None:
#         super(Unet,self).__init__()
        
#         downlayer = functools.partial(downsample,norm=norm,use_bias=use_bias)
#         self.down_1 = downlayer(input_nc,inn_nc,use_relu=False,use_norm=False)
#         self.down_2 = downlayer(inn_nc,inn_nc*2)
#         self.down_3 = downlayer(inn_nc*2,inn_nc*4)
#         self.down_4 = downlayer(inn_nc*4,inn_nc*8)
#         self.down_5 = downlayer(inn_nc*8,inn_nc*8)
#         self.down_6 = downlayer(inn_nc*8,inn_nc*8)
#         self.down_7 = downlayer(inn_nc*8,inn_nc*8)
#         self.down_8 = downlayer(inn_nc*8,inn_nc*8,use_norm=False)

#         uplayer = functools.partial(upsample,norm=norm,use_bias=use_bias)
#         self.up_1 = uplayer (inn_nc*8,inn_nc*8)
#         self.up_2 = uplayer (inn_nc*8*2,inn_nc*8)
#         self.up_3 = uplayer (inn_nc*8*2,inn_nc*8)
#         self.up_4 = uplayer (inn_nc*8*2,inn_nc*8)
#         self.up_5 = uplayer (inn_nc*8*2,inn_nc*4)
#         self.up_6 = uplayer (inn_nc*4*2,inn_nc*2)
#         self.up_7 = uplayer (inn_nc*2*2,inn_nc*1)
#         self.up_8 = uplayer (inn_nc*1*2,output_nc,use_norm=False)
#         self.tanh = nn.Tanh()

#     def forward(self,x, encode_only= False, both_feature_result = False):
        
#         if encode_only:
#             x_1 = self.down_1(x)
#             x_2 = self.down_2(x_1)
#             return x_2

#         else:
#             x_1 = self.down_1(x)
#             x_2 = self.down_2(x_1)
#             x_3 = self.down_3(x_2)
#             x_4 = self.down_4(x_3)
#             x_5 = self.down_5(x_4)
#             x_6 = self.down_6(x_5)
#             x_7 = self.down_7(x_6)
#             x_8 = self.down_8(x_7)
            
#             y_7 = self.up_1(x_8)
#             y_6 = self.up_2(torch.cat((x_7,y_7),1))
#             y_5 = self.up_3(torch.cat((x_6,y_6),1))
#             y_4 = self.up_4(torch.cat((x_5,y_5),1))
#             y_3 = self.up_5(torch.cat((x_4,y_4),1))
#             y_2 = self.up_6(torch.cat((x_3,y_3),1))
#             y_1 = self.up_7(torch.cat([y_2,x_2],1))
#             y_0 = self.up_8(torch.cat([x_1,y_1],1))

#             y  = (self.tanh(y_0)+1)/2
            
#         if both_feature_result:
            
#             return [y, x_2]
#         else:
#              return y



class GuidedFilter(nn.Module):
    def __init__(self, r=35, eps=1e-3, gpu_ids=None):    # only work for gpu case at this moment
        super(GuidedFilter, self).__init__()
        self.r = r
        self.eps = eps
        # self.device = torch.device('cuda:{}'.format(self.gpu_ids[0])) if self.gpu_ids else torch.device('cpu')  # get device name: CPU or GPU

        self.boxfilter = nn.AvgPool2d(kernel_size=2*self.r+1, stride=1,padding=self.r)

    def forward(self, I, p):
        """
        I -- guidance image, should be [0, 1]
        p -- filtering input image, should be [0, 1]
        """
        
        # N = self.boxfilter(self.tensor(p.size()).fill_(1))
        N = self.boxfilter( torch.ones(p.size()) )

        if I.is_cuda:
            N = N.cuda()

        # print(N.shape)
        # print(I.shape)
        # print('-----------')

        mean_I = self.boxfilter(I) / N
        mean_p = self.boxfilter(p) / N
        mean_Ip = self.boxfilter(I*p) / N
        cov_Ip = mean_Ip - mean_I * mean_p

        mean_II = self.boxfilter(I*I) / N
        var_I = mean_II - mean_I * mean_I

        a = cov_Ip / (var_I + self.eps)
        b = mean_p - a * mean_I
        mean_a = self.boxfilter(a) / N
        mean_b = self.boxfilter(b) / N

        return mean_a * I + mean_b    

# def rgb2hsv_tensor(image):
#     # input size: N*3*H*W
#     image = image.flatten(2).transpose(1,2)
#     V = torch.max(image,dim=2)[0]
#     d = torch.max(image,dim=2)[0]-torch.min(image,dim=2)[0]
#     S = torch.where(d==torch.tensor(0,device = image.device,dtype=torch.float32),torch.tensor(0,device = image.device,dtype=torch.float32),torch.div(d,V))
#     H = torch.where(V==image[:,:,0],60*(torch.div(image[:,:,1]-image[:,:,2],d)),60*(torch.div(image[:,:,2]-image[:,:,0],d)+2))
#     H = torch.where(V==image[:,:,2],60*(torch.div(image[:,:,0]-image[:,:,1],d)+4),H)
#     H = torch.where(d==0,torch.tensor(0,device = image.device,dtype=torch.float32),H)
#     H = H/360
#     # output size: N*(H*W)*3
#     return torch.cat((H.unsqueeze(2),S.unsqueeze(2),V.unsqueeze(2)),dim=2)

# def hsv2rgb_tensor(image):
#     # input size: N*(H*W)*3
#     H = image[:,:,0]*360
#     V = image[:,:,2]
#     S = image[:,:,1]
#     h = torch.div(H,60,rounding_mode='trunc')
#     f = H/60-h
#     p = V*(1-S)
#     q = V*(1-f*S)
#     t = V*(1-(1-f)*S)
#     output = (torch.eq(h.unsqueeze(2),0))*torch.cat((V.unsqueeze(2),t.unsqueeze(2),p.unsqueeze(2)),dim=2)
#     output = output + (torch.eq(h.unsqueeze(2),1))*torch.cat((q.unsqueeze(2),V.unsqueeze(2),p.unsqueeze(2)),dim=2)
#     output = output + (torch.eq(h.unsqueeze(2),2))*torch.cat((p.unsqueeze(2),V.unsqueeze(2),t.unsqueeze(2)),dim=2)
#     output = output + (torch.eq(h.unsqueeze(2),3))*torch.cat((p.unsqueeze(2),q.unsqueeze(2),V.unsqueeze(2)),dim=2)
#     output = output + (torch.eq(h.unsqueeze(2),4))*torch.cat((t.unsqueeze(2),p.unsqueeze(2),V.unsqueeze(2)),dim=2)
#     output = output + (torch.eq(h.unsqueeze(2),5))*torch.cat((V.unsqueeze(2),p.unsqueeze(2),q.unsqueeze(2)),dim=2)
#     output = output.transpose(1,2)
#     #  output size: N*3*(H*W)
#     return torch.clamp(output,0,1)
    
# def image_transfer_V(image,density):
#     image_hsv = rgb2hsv_tensor(image) 
#     image_hsv[:,:,2]  = torch.clamp(density*image_hsv[:,:,2],0,1)
#     image_rgb = hsv2rgb_tensor(image_hsv)
    
#     return image_rgb.view(image.shape[0],image.shape[1],image.shape[2],image.shape[3])

