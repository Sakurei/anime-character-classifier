import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

DATA_DIR = Path(__file__).resolve().parent.parent / "archive" / "dataset"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomZoomOut:
    """Paste the image onto a larger canvas at a random position, so the face
    becomes a smaller part of a bigger frame -- simulating the "zoomed out"
    framing of real-world illustrations, which our tightly-cropped training
    images never show the model.
    """

    def __init__(self, max_scale=2.5, p=0.5):
        self.max_scale = max_scale  # how much bigger the canvas can be, e.g. 2.5 = up to 2.5x the original size
        self.p = p  # probability of applying this per image; the rest stay untouched

    def __call__(self, img):
        if random.random() > self.p:
            return img

        w, h = img.size
        scale = random.uniform(1.2, self.max_scale)
        canvas_w, canvas_h = int(w * scale), int(h * scale)

        # random flat background color -- crude, but cheap and good enough
        # to teach the model "the face isn't always filling the whole frame"
        bg_color = tuple(random.randint(0, 255) for _ in range(3))
        canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)

        x = random.randint(0, canvas_w - w)
        y = random.randint(0, canvas_h - h)
        canvas.paste(img, (x, y))
        return canvas

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Stronger augmentation for the v2 fine-tuning experiment: crop jitter + rotation
# on top of the baseline flip/color-jitter, aimed at fighting the overfitting seen
# with TRAIN_TRANSFORM (train acc ~100% vs val ~86%).
TRAIN_TRANSFORM_STRONG = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# v5 experiment: same augmentation as TRAIN_TRANSFORM_STRONG, plus RandomZoomOut
# applied first (on the raw PIL image, before resize/crop) so the model also
# sees faces as a small part of a bigger frame -- targeting the real-world
# "full illustration" distribution shift diagnosed from out-of-dataset test images.
TRAIN_TRANSFORM_ZOOMOUT = transforms.Compose([
    RandomZoomOut(max_scale=2.5, p=0.5),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def stratified_split(data_dir=DATA_DIR, val_ratio=0.2, seed=42):
    """Split ImageFolder indices per class so every character is represented
    proportionally in both train and val sets."""
    train_base = ImageFolder(data_dir, transform=TRAIN_TRANSFORM)
    val_base = ImageFolder(data_dir, transform=VAL_TRANSFORM)

    class_indices = defaultdict(list)
    for idx, target in enumerate(train_base.targets):
        class_indices[target].append(idx)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for indices in class_indices.values():
        indices = indices.copy()
        rng.shuffle(indices)
        split_point = int(len(indices) * (1 - val_ratio))
        train_idx.extend(indices[:split_point])
        val_idx.extend(indices[split_point:])

    train_ds = Subset(train_base, train_idx)
    val_ds = Subset(val_base, val_idx)
    return train_ds, val_ds, train_base.classes


def stratified_split_train_val_test(data_dir=DATA_DIR, val_ratio=0.15, test_ratio=0.15, seed=42, train_transform=TRAIN_TRANSFORM):
    """Same idea as stratified_split, but carves out a held-out test set too.
    Val is used during training for model selection; test is only scored once
    at the end for an unbiased final number."""
    train_base = ImageFolder(data_dir, transform=train_transform)
    val_base = ImageFolder(data_dir, transform=VAL_TRANSFORM)
    test_base = ImageFolder(data_dir, transform=VAL_TRANSFORM)

    class_indices = defaultdict(list)
    for idx, target in enumerate(train_base.targets):
        class_indices[target].append(idx)

    rng = random.Random(seed)
    train_idx, val_idx, test_idx = [], [], []
    for indices in class_indices.values():
        indices = indices.copy()
        rng.shuffle(indices)
        n_val = round(len(indices) * val_ratio)
        n_test = round(len(indices) * test_ratio)
        val_idx.extend(indices[:n_val])
        test_idx.extend(indices[n_val:n_val + n_test])
        train_idx.extend(indices[n_val + n_test:])

    train_ds = Subset(train_base, train_idx)
    val_ds = Subset(val_base, val_idx)
    test_ds = Subset(test_base, test_idx)
    return train_ds, val_ds, test_ds, train_base.classes
