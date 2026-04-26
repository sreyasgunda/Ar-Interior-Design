import torch
import cv2
import numpy as np
from torchvision.transforms import Compose, Resize, ToTensor
from PIL import Image
import os

def generate_depth(image_path, output_path):

    # Load MiDaS model from torch hub
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    # Load transforms
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform

    # Load image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    input_batch = transform(image_rgb).to(device)

    # Predict depth
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    # Normalize depth map
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    depth_map = (depth_map * 255).astype(np.uint8)

    # Save depth image
    cv2.imwrite(output_path, depth_map)

    return output_path
