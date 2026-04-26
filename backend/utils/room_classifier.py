import os
import urllib.request
import torch
from torchvision import models, transforms
from PIL import Image

# We store Places365 files inside: backend/models/places365/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # backend/
MODEL_DIR = os.path.join(BASE_DIR, "models", "places365")
os.makedirs(MODEL_DIR, exist_ok=True)

WEIGHTS_PATH = os.path.join(MODEL_DIR, "resnet18_places365.pth.tar")
CATEGORIES_PATH = os.path.join(MODEL_DIR, "categories_places365.txt")

WEIGHTS_URL = "http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar"
CATEGORIES_URL = "https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt"

_device = torch.device("cpu")
_model = None
_classes = None

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def _download_if_needed():
    if not os.path.exists(WEIGHTS_PATH):
        print("Downloading Places365 weights...")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)

    if not os.path.exists(CATEGORIES_PATH):
        print("Downloading Places365 categories...")
        urllib.request.urlretrieve(CATEGORIES_URL, CATEGORIES_PATH)

def _load_classes():
    with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    # Lines look like: "/a/airfield 0"
    return [line.split(" ")[0].split("/")[2] for line in lines]

def _init_model():
    global _model, _classes
    _download_if_needed()
    _classes = _load_classes()

    model = models.resnet18(num_classes=365)
    checkpoint = torch.load(WEIGHTS_PATH, map_location=_device)

    # checkpoint contains state_dict with "module." prefix
    state_dict = checkpoint.get("state_dict", checkpoint)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_state_dict[k.replace("module.", "")] = v

    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    _model = model

def _map_places_to_room(label: str) -> str:
    lab = label.lower()

    # Bedroom-like
    if any(x in lab for x in ["bedroom", "bedchamber", "hotel_room", "dorm_room", "nursery"]):
        return "bedroom"

    # Kitchen-like
    if any(x in lab for x in ["kitchen", "kitchenette", "dining_room", "restaurant_kitchen", "pantry"
]):
        return "kitchen"

    # Living-like
    if any(x in lab for x in ["living_room", "lounge", "family_room", "parlor", "sitting_room"]):
        return "living"

    # Fallback for indoor scenes
    return "living"

def predict_room(image_path: str):
    """
    Returns dict:
    {
      room_type: living/kitchen/bedroom,
      confidence: float,
      places_label: str
    }
    """
    global _model
    if _model is None:
        _init_model()

    img = Image.open(image_path).convert("RGB")
    x = _transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = _model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top_prob, top_idx = torch.max(probs, dim=0)

    label = _classes[int(top_idx)]
    room_type = _map_places_to_room(label)

    return {
        "room_type": room_type,
        "confidence": float(top_prob.item()),
        "places_label": label
    }
