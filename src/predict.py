import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

from data import IMAGENET_MEAN, IMAGENET_STD
from face_crop import detect_and_crop_face

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "finetuned_v5_zoomout_best.pt"

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Each entry is one "view" of the input image fed to the model at prediction
# time. Predictions from all views get averaged (TTA) instead of trusting a
# single view.
TTA_TRANSFORMS = [
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=1.0),  # always flip
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),  # slight zoom-in
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
]


def load_model(checkpoint_path=DEFAULT_CHECKPOINT, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    classes = ckpt["classes"]

    model = resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(in_features, len(classes)))
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError:
        # checkpoint was saved without the Dropout wrapper (e.g. v1/v2 checkpoints)
        model.fc = nn.Linear(in_features, len(classes))
        model.load_state_dict(ckpt["model_state"])

    model = model.to(device)
    model.eval()
    return model, classes, device


def predict(image_path, model, classes, device, top_k=5, crop_face=True, use_tta=True):
    image = Image.open(image_path).convert("RGB")
    face_found = False
    if crop_face:
        image, face_found = detect_and_crop_face(image)

    if use_tta:
        # run every "view" of the image, average the resulting probabilities
        batch = torch.stack([t(image) for t in TTA_TRANSFORMS]).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).mean(dim=0)
    else:
        tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)

    top_probs, top_idx = probs.topk(top_k)
    results = [(classes[idx], prob.item()) for idx, prob in zip(top_idx.tolist(), top_probs)]
    return results, face_found


def main():
    parser = argparse.ArgumentParser(description="Predict anime character from a face image.")
    parser.add_argument("image", type=str, help="Path to the input image")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-face-crop", action="store_true", help="Skip face detection/crop preprocessing")
    parser.add_argument("--no-tta", action="store_true", help="Skip test-time augmentation (single view only)")
    args = parser.parse_args()

    model, classes, device = load_model(Path(args.checkpoint))
    results, face_found = predict(
        args.image, model, classes, device,
        top_k=args.top_k, crop_face=not args.no_face_crop, use_tta=not args.no_tta,
    )

    print(f"\nPrediksi buat: {args.image}")
    if not args.no_face_crop:
        status = "wajah terdeteksi & di-crop" if face_found else "wajah TIDAK terdeteksi, pakai gambar utuh"
        print(f"({status})")
    print()
    for rank, (character, prob) in enumerate(results, start=1):
        print(f"{rank}. {character:35s} {prob:.2%}")


if __name__ == "__main__":
    main()
