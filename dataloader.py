import os
from torch.utils.data import Dataset
from PIL import Image

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]
def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)
def make_dataset(dir, max_dataset_size=float("inf")):
    images = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir

    for root, _, fnames in sorted(os.walk(dir)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                images.append(path)
    return images[:min(max_dataset_size, len(images))]


class MyDataSet_single(Dataset):
    def __init__(self, dataset_path_list, transform=None):
        """
        dataset_type: ['train', 'test']
        """
        self.transform = transform
        self.dir_I = os.path.join(dataset_path_list) 
        self.I_paths = sorted(make_dataset(self.dir_I))
        self.I_size = len(self.I_paths) 
        
    def __getitem__(self, index):
        I_path = self.I_paths[index % self.I_size]
        I_img = Image.open(I_path).convert('RGB')
        I_img = image_crop(I_img)
        
        real_I = self.transform(I_img)
        image_name = I_path.split('/')[-1]
        return real_I, image_name

    def __len__(self):
        return self.I_size

def image_crop(image,size=8):
    h,w =image.size[0], image.size[1]
    if h%size | w%size:
        image = image.crop((0,0,h-h%8,w-w%8))
    return image