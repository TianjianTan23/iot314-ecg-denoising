"""Single-generation TFCDiff reference from the separately cloned authors' repository."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_dct as dct
import yaml

from prepare_data import DATA, validate_sources


def load_reference(upstream, device):
    validate_sources(upstream)
    sys.path.insert(0, str(upstream))
    from unet import UNet
    from diffusion import DDPM
    config = yaml.safe_load((upstream/"config/base.yaml").read_text())
    keys = ("in_channel","out_channel","inner_channel","channel_mults","attn_res",
            "res_blocks","dropout","seq_len","norm_groups")
    net = UNet(**{k:config["unet_config"][k] for k in keys})
    model = DDPM(net, config, "cpu")
    state = torch.load(upstream/"check_points/model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    if len(state) != 382 or sum(p.numel() for p in model.parameters() if p.requires_grad) != 4115009:
        raise ValueError("Unexpected model")
    return model.to(device).eval()


@torch.no_grad()
def generate(upstream):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_reference(upstream, device)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    if device == "mps":
        torch.mps.manual_seed(1)
    x = np.load(DATA/"X_test.npy")
    if x.shape != (5012,3600):
        raise ValueError("Expected 5,012 windows")
    pred = np.empty_like(x)
    for start in range(0,len(x),50):
        sl = slice(start,start+50)
        noisy = torch.from_numpy(x[sl]).float().unsqueeze(1).to(device)
        coeffs = dct.dct(noisy,norm="ortho")[:,:,:1000]/3.0
        out = model.denoising(coeffs)
        pred[sl] = dct.idct(F.pad(out,(0,2600))*3,norm="ortho").cpu().numpy()[:,0]
        print(f"Batch {start//50+1}/101",flush=True)
    np.save(DATA/"tfcdiff_pred.npy",pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream",type=Path)
    generate(parser.parse_args().upstream.resolve())
