import torch
import numpy as np
import random

from glob import glob
import os.path as osp

import re
import argparse

from torch.utils.data import DataLoader
import torch.utils.data as data
import torch.nn.functional as F
import torchvision.transforms as transforms

from PIL import Image

from logprint import log_print
from torchvision import models, transforms
import torch.nn as nn

import ipdb

from networks import Token

from tqdm import tqdm

def imthumbnail(img: Image, imsize: int):
    img.thumbnail((imsize, imsize), Image.LANCZOS)
    return img

def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')

# class ImageFromList(data.Dataset):
#     def __init__(self, Image_paths=None, imsize=None, bbox=None, loader=pil_loader):
#         super(ImageFromList, self).__init__()
#         self.Image_paths = Image_paths
#         self.transforms = transforms.Compose([transforms.ToTensor(), transforms.Resize(imsize), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
#         self.bbox = bbox
#         self.imsize = imsize
#         self.loader = loader
#         self.len = len(Image_paths)

#     def __getitem__(self, index):
#         path = self.Image_paths[index]
#         img = self.loader(path)
        
#         # img = imthumbnail(img, self.imsize)
#         if self.transforms is not None:
#             img = self.transforms(img)

#         return img

#     def __len__(self):
#         return self.len

def imresize(img, imsize):
    if isinstance(imsize, tuple):
        img = transforms.Resize(imsize)(img)
    else:
        img = transforms.Resize((imsize, imsize))(img)
    return img

class ImageFromList(data.Dataset):
    def __init__(self, Image_paths=None, transforms=None, imsize=None, bbox=None, loader=pil_loader):
        super(ImageFromList, self).__init__()
        self.Image_paths = Image_paths
        self.transforms = transforms
        self.bbox = bbox
        self.imsize = imsize
        self.loader = loader
        self.len = len(Image_paths)

    def __getitem__(self, index):
        path = self.Image_paths[index]
        img = self.loader(path)
        imfullsize = max(img.size)

        if self.bbox is not None:
            img = img.crop(self.bbox[index])

        if self.imsize is not None:
            img = imresize(img, self.imsize)
            # if self.bbox is not None:
            #     img = imthumbnail(img, self.imsize * max(img.size) / imfullsize)
            # else:
            #     img = imthumbnail(img, self.imsize)

        if self.transforms is not None:
            img = self.transforms(img)

        return img

    def __len__(self):
        return self.len


# @torch.no_grad()
# def extract_vectors(net, loader, ms=[1], device=torch.device('cuda'), bs=1, total=None):
#     vecs = torch.zeros(total, 1024)
#     if len(ms) == 1:
#         for i, input in enumerate(loader):
#             result = net(input.to(device)).cpu().data.squeeze()
#             vecs[i*bs:(i+1)*bs, :] = result
#             print('\r>>>> {}/{} done...'.format(i + 1, len(loader)), end='')
#     else:
#         for i, input in enumerate(loader):
#             vec = torch.zeros(1024)
#             for s in ms:
#                 if s == 1:
#                     input_ = input.clone()
#                 else:
#                     input_ = F.interpolate(input, scale_factor=s, mode='bilinear', align_corners=False)
#                 vec += net.forward_test(input_.to(device)).cpu().data.squeeze()
#             vec /= len(ms)
#             vecs[i, :] = F.normalize(vec, p=2, dim=0)
#             print('\r>>>> {}/{} done...'.format(i + 1, len(loader)), end='')
#     return vecs

@torch.no_grad()
def extract_vectors(net, loader, ms=[1], device=torch.device('cuda'), img_size=0, batch_size=1):
    net.eval()
    vecs = torch.zeros(img_size, net.outputdim)
    ms = [1]
    if len(ms) == 1:
        for i, input in enumerate(tqdm(loader, desc='Processing', total=len(loader))):
            vecs[i * batch_size:(i+1) * batch_size, :] = net.forward_test(input.to(device)).cpu().data.squeeze()
            print('\r>>>> {}/{} done...'.format(i + 1, len(loader)), end='')
    else:
        for i, input in enumerate(tqdm(loader, desc='Processing', total=len(loader))):
            vec = torch.zeros(input.shape[0], net.outputdim)
            for s in ms:
                if s == 1:
                    input_ = input.clone()
                else:
                    input_ = F.interpolate(input, scale_factor=s, mode='bilinear', align_corners=False)
                vec += net.forward_test(input_.to(device)).cpu().data.squeeze()
            vec /= len(ms)
            vecs[i * batch_size:(i+1) * batch_size, :] = F.normalize(vec, p=2, dim=0)
            print('\r>>>> {}/{} done...'.format(i + 1, len(loader)), end='')
    return vecs

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def euclidean_distance_matrix(a, b):
    # 배치 크기 설정
    batch_size = 16  # 예시 값, 실제 환경에 맞게 조절 필요

    # 결과 저장을 위한 텐서 초기화
    dist = torch.empty((a.size(0), b.size(0)), device=a.device)

    # 배치별로 연산 수행
    for i in range(0, a.size(0), batch_size):
        end_i = min(i + batch_size, a.size(0))
        for j in range(0, b.size(0), batch_size):
            end_j = min(j + batch_size, b.size(0))
            diff = a[i:end_i].unsqueeze(1) - b[j:end_j].unsqueeze(0)
            dist[i:end_i, j:end_j] = torch.sqrt(torch.sum(diff ** 2, dim=2))

    return dist
    
def cosine_similarity_matrix(a, b):
    batch_size = 16
    sim = torch.empty((a.size(0), b.size(0)), device=a.device)
    a = F.normalize(a, p=2, dim=1)
    b = F.normalize(b, p=2, dim=1)
    
    for i in range(0, a.size(0), batch_size):
        end_i = min(i + batch_size, a.size(0))
        for j in range(0, b.size(0), batch_size):
            end_j = min(j + batch_size, b.size(0))
            dot_product = torch.matmul(a[i:end_i], b[j:end_j].t())
            sim[i:end_i, j:end_j] = 1 - dot_product
            
    return sim


@torch.no_grad()
def test(args, net, ms=[1, 2**(1 / 2), (1 / 2)**(1 / 2)], device=torch.device('cuda')):
    image_size = (1024, 1024)

    # pattern = r'.*/(\d+)\..*'
    # ref_images = sorted(glob(osp.join(args.ref, '*')), key=lambda x: int(re.search(pattern, x).group(1)))
    # qimages = sorted(glob(osp.join(args.query, '*')), key=lambda x: int(re.search(pattern, x).group(1)))
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])

    pattern = r"/([^/]+)\."
    ref_images = glob(osp.join(args.ref, '*'))
    query_images = glob(osp.join(args.query, '*'))

    ref_names = list(map(lambda x: re.search(pattern, x).group(1), ref_images))
    ref_indices = {name: i for i, name in enumerate(ref_names)}
    query_order = list(map(lambda x: re.search(pattern, x).group(1), query_images))

    query_loader = DataLoader(ImageFromList(Image_paths=query_images, imsize=image_size, bbox=None, transforms=transform), batch_size=16, shuffle=False, num_workers=16, pin_memory=True)
    ref_loader = DataLoader(ImageFromList(Image_paths=ref_images, imsize=image_size, bbox=None, transforms=transform), batch_size=16, shuffle=False, num_workers=16, pin_memory=True)

    for kind, loader, images in zip(['query', 'ref'], [query_loader, ref_loader], [query_images, ref_images]):
        if not osp.exists(f'./embeddings/{kind}_embeddings.npy'):
            np.save(f'./embeddings/{kind}_embeddings.npy', extract_vectors(net, loader, ms, device, len(images), 16).numpy())

    query_vecs = torch.from_numpy(np.load('embeddings/query_embeddings.npy')).float().to(device)
    ref_vecs = torch.from_numpy(np.load('embeddings/ref_embeddings.npy')).float().to(device)

    # search, rank, and print
    # distances = euclidean_distance_matrix(query_vecs, ref_vecs) # [300, 1175]
    distances = cosine_similarity_matrix(query_vecs, ref_vecs)
    sorted_distances, sorted_indices = torch.sort(distances, dim=1) # [300, 1175]
    log_print(sorted_indices, sorted_distances, query_order, ref_indices, ref_names, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="This script processes some arguments.")
    parser.add_argument('--query', type=str, default='/home/miruware/storage3/ieoo0321/PoliceLab_Data/test1689', help='query path')
    parser.add_argument('--ref', type=str, default='/home/miruware/storage3/ieoo0321/PoliceLab_Data/registration/bir_shoe_group_1', help='reference path')
    parser.add_argument('--save', type=str, default='/home/miruware/ieoo0321/Origin_Token/Output', help='The path to save vector output')
    parser.add_argument('--testcsv', type=str, default="./label_jk_32456_group_1.csv", help='gt csv path')
    
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Token(mode='infer').to(device)
    resume = './checkpoint/best_checkpoint.pth'
    state_dict = torch.load(resume, map_location='cpu', weights_only=False)['state_dict']
    
    msg = model.load_state_dict(state_dict, strict=False)
    model.eval()

    seed = 11
    set_seed(seed)

    test(args, net=model, device=device)
    