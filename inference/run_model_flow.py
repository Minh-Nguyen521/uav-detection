#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING / "scripts"))
sys.path.insert(0, str(TRAINING))

from density_net import build_model, DensitySpec  # noqa: E402


def save_map(arr, path, cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(3, 3), dpi=200)
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tiny_in512_seed42")
    ap.add_argument(
        "--image", default=None, help="path to a VisDrone frame; default picks one from val"
    )
    ap.add_argument(
        "--out", default="/Users/minh/Code/Project/NienLuan/ChuyenNganh/images/model_flow"
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- pick image -----------------------------------------------------
    if args.image:
        img_path = Path(args.image)
    else:
        val_dir = TRAINING / "data" / "VisDrone2019-DET-val" / "images"
        img_path = sorted(val_dir.glob("*.jpg"))[3]
    image = np.asarray(Image.open(img_path).convert("RGB"))
    h, w = image.shape[:2]
    print(f"image: {img_path.name} ({w}x{h})")

    # --- load model -----------------------------------------------------
    mod_dir = TRAINING / "models" / args.run
    ckpt = next(mod_dir.glob("density_*_best.pth"))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    spec = DensitySpec(**state["spec"])
    model = build_model(
        state["arch"], spec, objective=state.get("objective", "density"), pretrained=False
    )
    model.load_state_dict(state["model"])
    model.eval()
    print(f"model: {state['arch']}  input={spec.input_size}  grid={spec.grid}")

    # --- input ----------------------------------------------------------
    inp_dir = out / "input"
    inp_dir.mkdir(exist_ok=True)
    Image.fromarray(image).save(inp_dir / "frame_rgb.png")

    t = torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2, 0, 1)[None]
    t = t.float().div_(255.0)
    t = F.interpolate(
        t, size=(spec.input_size, spec.input_size), mode="bilinear", align_corners=False
    )
    squashed = (t[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(squashed).save(inp_dir / "input_512.png")

    # --- forward with hooks --------------------------------------------
    acts = {}
    hooks = []
    wanted = {"stem.0", "stem.1", "stem.2", "stem.3", "neck.0", "neck.1", "head"}
    for name, module in model.named_modules():
        if name not in wanted:
            continue

        def make(name):
            def hook(m, i, o):
                if isinstance(o, torch.Tensor):
                    acts[name] = o.detach()

            return hook

        hooks.append(module.register_forward_hook(make(name)))

    with torch.no_grad():
        raw = model(t)[0].float()  # (2, grid, grid)
    for hk in hooks:
        hk.remove()

    # --- save per-stage feature maps -----------------------------------
    for name, act in acts.items():
        a = act[0]  # drop batch
        if a.dim() != 3:
            continue
        chan_mean = a.mean(0).numpy()
        stage_dir = out / name.replace(".", "_")
        stage_dir.mkdir(exist_ok=True)
        save_map(chan_mean, stage_dir / "mean.png", cmap="magma")
        # also save the max-activation channel for richness
        cmax = a.max(0).values.numpy()
        save_map(cmax, stage_dir / "max.png", cmap="magma")
        print(f"  {name}: {tuple(a.shape)}")

    # --- head / density / scale ----------------------------------------
    # objective may be binary (1 channel) or density (2 channels)
    if raw.shape[0] >= 2:
        dens_raw = np.clip(raw[0].numpy(), 0, None)
        scale_raw = np.clip(raw[1].numpy(), 0, None)
    else:
        dens_raw = np.clip(raw[0].numpy(), 0, None)
        scale_raw = np.zeros_like(dens_raw)  # no scale output

    head_dir = out / "head"
    head_dir.mkdir(exist_ok=True)
    save_map(dens_raw, head_dir / "density_raw.png", cmap="viridis")
    if raw.shape[0] >= 2:
        save_map(scale_raw, head_dir / "scale_raw.png", cmap="viridis")

    # resample to frame grid (same as predict_density_map)
    cell_px = 32
    gw = max(1, int(np.ceil(w / cell_px)))
    gh = max(1, int(np.ceil(h / cell_px)))

    def resample_sum_preserving(a, gh, gw):
        tt = torch.from_numpy(a)[None, None].float()
        r = F.interpolate(tt, size=(gh, gw), mode="bilinear", align_corners=False)
        r = r[0, 0].numpy()
        s = r.sum()
        return r * (a.sum() / s) if s > 1e-9 else r

    dens_grid = resample_sum_preserving(dens_raw, gh, gw)

    grid_dir = out / "density"
    grid_dir.mkdir(exist_ok=True)
    save_map(dens_grid, grid_dir / "density_grid.png", cmap="viridis")
    if raw.shape[0] >= 2:
        scale_grid = F.interpolate(
            torch.from_numpy(scale_raw)[None, None].float(),
            size=(gh, gw),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        save_map(scale_grid, grid_dir / "scale_grid.png", cmap="viridis")

    print(f"\ndensity sum (should equal object count): {dens_grid.sum():.2f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
