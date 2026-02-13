# Neural Style Transfer Core Module - FIXED VERSION (No Grad Errors)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("✅ NST Module Loading...")
print("="*80)

# ============================================================================
# 1. DEVICE SETUP
# ============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device: {device}")
if device.type == 'cuda':
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# 2. IMAGE FUNCTIONS
# ============================================================================

def load_image(image_path, max_size=512):
    image = Image.open(image_path).convert('RGB')
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return image

def image_to_tensor(image, device):
    loader = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    tensor = loader(image).unsqueeze(0)
    return tensor.to(device)

def tensor_to_image(tensor):
    unloader = transforms.Compose([
        transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        ),
        transforms.ToPILImage()
    ])
    image = tensor.detach().cpu().clone().squeeze(0)
    return unloader(image)

# ============================================================================
# 3. VGG19 MODEL
# ============================================================================

class VGG19(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(pretrained=True)
        self.features = vgg.features

        for p in self.features.parameters():
            p.requires_grad_(False)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.features(x)

# ============================================================================
# 4. LOSS FUNCTIONS
# ============================================================================

def gram_matrix(x):
    b, c, h, w = x.size()
    x = x.view(b, c, h*w)
    gram = torch.bmm(x, x.transpose(1,2))
    return gram / (b * c * h * w)

def content_loss(g_f, c_f):
    return F.mse_loss(g_f, c_f)

def style_loss(g_f, s_f):
    return F.mse_loss(gram_matrix(g_f), gram_matrix(s_f))

# ============================================================================
# 5. MAIN NST ENGINE — FIXED VERSION
# ============================================================================

class NeuralStyleTransfer:
    def __init__(self, device=device):
        self.device = device
        self.model = VGG19().to(device)
        self.model.eval()

        self.content_layer = '21'
        self.style_layers = ['1','6','11','20','29']

    ###############################################################
    # ⭐ FIXED: extract_features() with detach option
    ###############################################################
    def extract_features(self, x, detach=False):
        features = {}
        
        for name, layer in self.model.features._modules.items():
            x = layer(x)

            if name in self.style_layers:
                features[f'style_{name}'] = x.detach() if detach else x

            if name == self.content_layer:
                features['content'] = x.detach() if detach else x

        return features

    ###############################################################
    # ⭐ MAIN STYLE TRANSFER FUNCTION — FIXED
    ###############################################################
    def stylize(self, content_image_path, style_image_path,
                steps=300, style_weight=1000, content_weight=1,
                learning_rate=0.003):

        content_img = load_image(content_image_path)
        style_img = load_image(style_image_path)
        style_img = style_img.resize(content_img.size, Image.Resampling.LANCZOS)

        content_tensor = image_to_tensor(content_img, self.device)
        style_tensor = image_to_tensor(style_img, self.device)

        # extract without grads
        with torch.no_grad():
            content_features = self.extract_features(content_tensor, detach=True)
            style_features = self.extract_features(style_tensor, detach=True)

        # generated image
        generated = content_tensor.clone().detach().requires_grad_(True)

        optimizer = optim.Adam([generated], lr=learning_rate)

        print("\n🔄 Starting optimization...\n")

        for step in tqdm(range(steps), ncols=70):

            optimizer.zero_grad()

            # extract WITH grads
            gen_features = self.extract_features(generated, detach=False)

            # compute losses
            c_loss = content_loss(gen_features['content'], content_features['content'])
            s_loss = 0
            for layer in self.style_layers:
                s_loss += style_loss(gen_features[f'style_{layer}'],
                                     style_features[f'style_{layer}'])

            total_loss = content_weight * c_loss + style_weight * s_loss

            # backward
            total_loss.backward()
            optimizer.step()

            if (step+1) % 50 == 0:
                print(f"Step {step+1}/{steps} | Total: {total_loss.item():.2f}")

        print("\n✅ DONE!")

        return tensor_to_image(generated)

# ============================================================================
# 7. EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("✅ NST MODULE READY — NO GRADIENT ERRORS!")
    print("="*80)
