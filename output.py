import torch
import numpy as np
import pandas as pd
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
from tqdm import tqdm

from networks import Token

# ========== CHANGE THIS NUMBER ONLY ==========
REF_NUM = 16730 # Change to 131 or 16730
# =============================================

def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')

def imresize(img, imsize):
    img = transforms.Resize(imsize)(img)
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

        if self.bbox is not None:
            img = img.crop(self.bbox[index])

        if self.imsize is not None:
            img = imresize(img, (self.imsize, self.imsize))

        if self.transforms is not None:
            img = self.transforms(img)

        return img

    def __len__(self):
        return self.len

@torch.no_grad()
def extract_vectors(net, loader, device, img_size, batch_size):
    net.eval()
    vecs = torch.zeros(img_size, net.outputdim)
    
    for i, input in enumerate(tqdm(loader, desc='Extracting vectors', total=len(loader))):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, img_size)
        vecs[start_idx:end_idx, :] = net.forward_test(input.to(device)).cpu().data.squeeze()
    
    return vecs

def cosine_similarity_matrix_batch(query_vecs, ref_vecs, batch_size=100):
    """Calculate cosine similarity in batches for memory efficiency"""
    query_vecs = F.normalize(query_vecs, p=2, dim=1)
    ref_vecs = F.normalize(ref_vecs, p=2, dim=1)
    
    similarities = torch.zeros(query_vecs.size(0), ref_vecs.size(0))
    
    for i in range(0, query_vecs.size(0), batch_size):
        end_i = min(i + batch_size, query_vecs.size(0))
        batch_sim = torch.mm(query_vecs[i:end_i], ref_vecs.t())
        similarities[i:end_i] = batch_sim
    
    return similarities

def load_representative_names(file_path):
    """Load representative image names from CSV file"""
    # Add .csv extension if not present
    if not file_path.endswith('.csv'):
        file_path += '.csv'
    
    df = pd.read_csv(file_path)
    # Assume the first column contains the representative names
    names = df.iloc[:, 0].tolist()
    return names

def find_image_paths(data_folder, image_names):
    """Find full paths for given image names in data folder"""
    image_paths = []
    
    for name in image_names:
        # Try different extensions
        for ext in ['.jpg', '.jpeg', '.png']:
            full_path = osp.join(data_folder, name + ext)
            if osp.exists(full_path):
                image_paths.append(full_path)
                break
        else:
            # If no extension works, try the name as is
            full_path = osp.join(data_folder, name)
            if osp.exists(full_path):
                image_paths.append(full_path)
            else:
                print(f"Warning: Image not found for {name}")
    
    return image_paths

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def process_similarity_matching(args, net, device):
    """Main function to process similarity matching between groups"""
    
    # Load representative names
    print("Loading representative image names...")
    query_names = load_representative_names(args.query_representatives)
    ref_names = load_representative_names(args.ref_representatives)
    
    print(f"Query representatives: {len(query_names)}")
    print(f"Reference images: {len(ref_names)}")
    
    # Find image paths
    print("Finding image paths...")
    query_paths = find_image_paths(args.data_folder, query_names)
    ref_paths = find_image_paths(args.data_folder, ref_names)
    
    print(f"Found query images: {len(query_paths)}")
    print(f"Found ref images: {len(ref_paths)}")
    
    # Data preprocessing
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    
    # Create data loaders
    batch_size = 50
    image_size = 1024
    
    query_loader = DataLoader(
        ImageFromList(Image_paths=query_paths, imsize=image_size, transforms=transform),
        batch_size=batch_size, shuffle=False, num_workers=16, pin_memory=True
    )
    
    ref_loader = DataLoader(
        ImageFromList(Image_paths=ref_paths, imsize=image_size, transforms=transform),
        batch_size=batch_size, shuffle=False, num_workers=16, pin_memory=True
    )
    
    # Extract vectors
    print("Extracting query vectors...")
    query_vecs = extract_vectors(net, query_loader, device, len(query_paths), batch_size)
    
    print("Extracting reference vectors...")
    ref_vecs = extract_vectors(net, ref_loader, device, len(ref_paths), batch_size)
    
    # Calculate similarities
    print("Computing similarities...")
    similarities = cosine_similarity_matrix_batch(query_vecs, ref_vecs, batch_size=100)
    
    # Process results and save (only save rows with matches above threshold)
    results = []
    for i, query_name in enumerate(query_names):
        # Find matches above threshold
        high_sim_indices = torch.where(similarities[i] >= args.threshold)[0]
        
        if len(high_sim_indices) > 0:  # Only add to results if there are matches
            matched_refs = [ref_names[idx] for idx in high_sim_indices]
            # Format as list string: ['a', 'b'] instead of a,b
            if len(matched_refs) == 1:
                matched_refs_str = f"['{matched_refs[0]}']"
            else:
                matched_refs_formatted = "', '".join(matched_refs)
                matched_refs_str = f"['{matched_refs_formatted}']"
            
            results.append({
                'representative': query_name,
                'matched_images': matched_refs_str
            })
    
    # Save results (only rows with matches)
    output_file = f"{args.output_dir}/results_{REF_NUM}.csv"
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    
    print(f"Results saved to: {output_file}")
    print(f"Total groups with matches: {len(results)}")
    print(f"Total groups processed: {len(query_names)}")
    print(f"Match rate: {len(results)/len(query_names)*100:.2f}%")

def main():
    parser = argparse.ArgumentParser(description="Group similarity matching for image clustering")
    parser.add_argument('--data_folder', type=str, 
                       default='/home/miruware/storage3/ieoo0321/PoliceLab_Data/registration/bir_shoe_rgb',
                       help='Path to image data folder')
    parser.add_argument('--query_representatives', type=str,
                       default='./group_info/10932_list',
                       help='Path to query representatives file')
    parser.add_argument('--ref_representatives', type=str,
                       default=f'./group_info/{REF_NUM}_list',
                       help='Path to reference representatives file')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Directory to save output files')
    parser.add_argument('--threshold', type=float, default=0.8,
                       help='Similarity threshold for matching')
    parser.add_argument('--model_path', type=str, default='./checkpoint/epoch270_pretrain.pth',
                       help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    # Create output directory
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = Token(mode='infer').to(device)
    state_dict = torch.load(args.model_path, map_location='cpu', weights_only=False)['state_dict']
    msg = model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("Model loaded successfully")
    
    # Set seed for reproducibility
    seed = 11
    set_seed(seed)
    
    # Process similarity matching
    process_similarity_matching(args, model, device)

if __name__ == "__main__":
    main()