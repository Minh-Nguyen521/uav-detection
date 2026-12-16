#!/usr/bin/env python3
"""Experimental: Inject density predictions into YOLO as priors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _bootstrap as B

B.require("torch", "pip install torch")
B.require("PIL", "pip install pillow")

import torch
import torch.nn.functional as F
from PIL import Image


def generate_density_maps(data_dir: Path, out_dir: Path, arch: str = "tiny",
                          input_size: int = 512, cell_px: int = 32):
    """Generate density maps for all images in a dataset.
    
    Args:
        data_dir: Path to VisDrone split (images + annotations)
        out_dir: Output directory for density maps (NPY format)
        arch: Density network architecture
        input_size: Network input size
        cell_px: Cell size in image pixels (default 32)
    """
    from density_net import DensitySpec, build_model, predict_density_map
    
    spec = DensitySpec(input_size=input_size, stride=16, sigma_cells=1.0)
    model = build_model(arch, spec, objective="density", pretrained=True)
    
    # Load checkpoint if available
    ckpt_path = B.CKPT_DIR / "density" / f"density_{arch}_density_in{input_size}_seed0_best.pth"
    if ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(blob["model"])
        print(f"Loaded checkpoint: {ckpt_path}")
    
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    img_dir = data_dir / "images"
    ann_dir = data_dir / "annotations"
    
    for img_path in sorted(img_dir.glob("*.jpg")):
        # Load image
        img = np.array(Image.open(img_path).convert("RGB"))
        h, w = img.shape[:2]
        
        # Predict density map
        dm = predict_density_map(model, img, spec, device="cpu", cell_px=cell_px)
        
        # Save density and scale maps
        base_name = img_path.stem
        np.save(out_dir / f"{base_name}_density.npy", dm.density)
        np.save(out_dir / f"{base_name}_scale.npy", dm.scale)
        
        # Also save as PNG for visualization (density scaled to 0-255)
        dens_vis = (dm.density / max(1e-6, dm.density.max()) * 255).astype(np.uint8)
        Image.fromarray(dens_vis).save(out_dir / f"{base_name}_density.png")
    
    print(f"Generated density maps for {len(list(img_dir.glob('*.jpg')))} images")


def augment_yolo_input_with_density(image: np.ndarray, density_map: np.ndarray,
                                    target_size: tuple[int, int]) -> np.ndarray:
    """Augment RGB image with density map as 4th channel.
    
    Args:
        image: HWC uint8 RGB image
        density_map: HxW float density map (same resolution as original image)
        target_size: (width, height) for final input size
        
    Returns:
        4-channel tensor (CHW) ready for YOLO input
    """
    from PIL import Image
    
    # Resize density map to match image if needed
    if density_map.shape[:2] != image.shape[:2]:
        dm_pil = Image.fromarray(density_map)
        dm_resized = dm_pil.resize((image.shape[1], image.shape[0]), Image.BILINEAR)
        density_map = np.array(dm_resized)
    
    # Stack RGB + density
    rgb_pil = Image.fromarray(image)
    dens_pil = Image.fromarray(
        (density_map / max(1e-6, density_map.max()) * 255).astype(np.uint8)
    )
    
    # Concatenate channels
    combined = Image.merge("RGBA", [rgb_pil, dens_pil])
    
    # Resize to target size (YOLO input)
    combined_resized = combined.resize(target_size, Image.BILINEAR)
    
    # Convert to tensor (CHW, float, normalized)
    arr = np.array(combined_resized).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # RGBA -> CHW
    
    return tensor


def train_yolo_with_density(density_dir: Path, weights: str, epochs: int = 100,
                            batch_size: int = 16, imgsz: int = 640):
    """Train YOLO with density-augmented inputs.
    
    WARNING: This requires a modified YOLO implementation that accepts
    4-channel inputs. Standard Ultralytics YOLO expects 3 channels.
    
    Args:
        density_dir: Directory with density maps (NPY or PNG)
        weights: Pretrained YOLO weights (e.g., yolov8s.pt)
        epochs: Training epochs
        batch_size: Batch size
        imgsz: Input image size
    """
    print("This requires a custom YOLO implementation.")
    print("Options:")
    print("  1. Modify Ultralytics YOLO to accept 4-channel inputs")
    print("  2. Use a custom training loop with density augmentation")
    print("  3. Preprocess all images offline to 4-channel PNGs")
    print("")
    print("For option 3 (simplest):")
    print(f"  python3 yolo_density_prior.py preprocess --density-dir {density_dir} --out-dir augmented_images")
    print("  then train with: yolo detect train data=custom.yaml model=yolov8s.pt epochs={epochs}")
    print("")
    print("Note: This changes the detector architecture and breaks the")
    print("      'detector-agnostic' claim of the thesis.")


def main():
    parser = argparse.ArgumentParser(description="Density-YOLO integration experiments")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Generate density maps
    gen_parser = subparsers.add_parser("generate", help="Generate density maps for dataset")
    gen_parser.add_argument("--data-dir", type=Path, required=True)
    gen_parser.add_argument("--out-dir", type=Path, required=True)
    gen_parser.add_argument("--arch", default="tiny", choices=["tiny", "resnet18", "vit_tiny"])
    gen_parser.add_argument("--input-size", type=int, default=512)
    gen_parser.add_argument("--cell-px", type=int, default=32)
    
    # Train YOLO with density
    train_parser = subparsers.add_parser("train", help="Train YOLO with density priors")
    train_parser.add_argument("--density-dir", type=Path, required=True)
    train_parser.add_argument("--weights", default="yolov8s.pt")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--imgsz", type=int, default=640)
    
    # Preprocess images to 4-channel
    prep_parser = subparsers.add_parser("preprocess", help="Preprocess images to 4-channel")
    prep_parser.add_argument("--density-dir", type=Path, required=True)
    prep_parser.add_argument("--image-dir", type=Path, required=True)
    prep_parser.add_argument("--out-dir", type=Path, required=True)
    prep_parser.add_argument("--imgsz", type=int, default=640)
    
    args = parser.parse_args()
    
    if args.command == "generate":
        generate_density_maps(args.data_dir, args.out_dir, args.arch,
                             args.input_size, args.cell_px)
    elif args.command == "train":
        train_yolo_with_density(args.density_dir, args.weights, args.epochs,
                               args.batch_size, args.imgsz)
    elif args.command == "preprocess":
        print("Preprocessing not implemented yet. Use 'generate' first.")
    else:
        parser.print_help()


if __name__ == "__main__":
    raise SystemExit(main())
