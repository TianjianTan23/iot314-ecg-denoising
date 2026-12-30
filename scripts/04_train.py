# -*- coding: utf-8 -*-
"""Train A or B for one seed, 40 epochs, paired init/permutation."""
from __future__ import annotations
import sys, json, time, math, csv
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from common import (
    BATCH, EPOCHS, LR0, LR1, UPDATES_PER_EPOCH, TAIL_BATCH, N_FIT, N_VAL,
    DEV_RECORDS, save_json, sha_arr, EXPECTED_PARAMS, METRIC_BATCH,
)
from frontend import load_or_make_fir
from model import LightUNet, count_params, init_weights_seed
from losses import loss_A_batch, loss_B_batch
from pipeline import DenoisePipeline
from metrics import author_metrics_batched

def cosine_lr(epoch: int, epochs: int = EPOCHS, lr0: float = LR0, lr1: float = LR1) -> float:
    # epoch 0..epochs-1; cosine from lr0 to lr1 over 40 epochs
    if epochs <= 1:
        return lr1
    t = epoch / (epochs - 1)
    return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * t))

def permute_indices(n: int, seed: int, epoch: int) -> np.ndarray:
    rs = np.random.RandomState(seed * 10007 + epoch * 17 + 123)
    return rs.permutation(n)

def state_digest(model: torch.nn.Module) -> str:
    parts = []
    for k, v in model.state_dict().items():
        parts.append(k.encode())
        parts.append(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    import hashlib
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()

@torch.no_grad()
def validate_imsnr(pipe, X_val, y_val, device, records):
    pipe.eval()
    preds = []
    bs = 64
    for start in range(0, len(X_val), bs):
        xb = torch.from_numpy(X_val[start:start+bs]).to(device)
        yb, *_ = pipe(xb)
        preds.append(yb.cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    m = author_metrics_batched(y_val, X_val, pred, METRIC_BATCH)
    rec_im = {}
    for rid in DEV_RECORDS:
        idx = [i for i, r in enumerate(records) if r == rid]
        rec_im[rid] = float(np.mean(m["ImSNR"][idx]))
    return float(np.mean(list(rec_im.values()))), pred, m, rec_im

def train_one(root: Path, family: str, seed: int):
    assert family in ("A", "B")
    root = Path(root)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = root / "results" / "train" / f"seed{seed}_{family}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = root / "checkpoints" / f"seed{seed}_{family}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_fit = np.load(root / "data/X_fit.npy")
    y_fit = np.load(root / "data/y_fit.npy")
    X_val = np.load(root / "data/X_val.npy")
    y_val = np.load(root / "data/y_val.npy")
    import csv as _csv
    records = [row["record"] for row in _csv.DictReader((root/"data/val_index.csv").open())]

    h = load_or_make_fir(root / "data/ref/fir_coeffs_fp32.npy")
    pipe = DenoisePipeline(torch.from_numpy(h))  # init on CPU first
    # Paired init: same seed for A and B
    init_path = root / "checkpoints" / f"seed{seed}_init.pt"
    if family == "A":
        init_weights_seed(pipe.cnn, seed)
        torch.save(pipe.cnn.state_dict(), init_path)
    else:
        ref = torch.load(init_path, map_location="cpu")
        pipe.cnn.load_state_dict(ref)
    nparam = count_params(pipe.cnn)
    assert nparam == EXPECTED_PARAMS, nparam
    init_hash = state_digest(pipe.cnn)
    save_json(out_dir / "init_weight_sha256.json", {"sha256": init_hash, "n_params": nparam, "seed": seed, "family": family})
    if family == "B":
        a_init = json.loads((root/"results/train"/f"seed{seed}_A"/"init_weight_sha256.json").read_text())
        assert init_hash == a_init["sha256"], (init_hash, a_init["sha256"])
    pipe = pipe.to(device)

    opt = torch.optim.Adam(pipe.cnn.parameters(), lr=LR0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    loss_fn = loss_A_batch if family == "A" else loss_B_batch

    epoch_rows = []
    best_score = -1e30
    best_epoch = -1
    best_path = out_dir / "best.pt"
    start_epoch = 0
    resume_path = ckpt_dir / "resume.pt"
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu")
        pipe.cnn.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["next_epoch"]
        best_score = ck["best_score"]
        best_epoch = ck["best_epoch"]
        epoch_rows = ck.get("epoch_rows", [])
        print(f"RESUMED seed{seed}_{family} from epoch {start_epoch}", flush=True)

    log_path = root / "logs" / f"train_seed{seed}_{family}.log"
    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + chr(10))

    log(f"START family={family} seed={seed} device={device} init={init_hash[:12]}")

    for epoch in range(start_epoch, EPOCHS):
        pipe.train()
        lr = cosine_lr(epoch)
        for pg in opt.param_groups:
            pg["lr"] = lr
        perm = permute_indices(N_FIT, seed, epoch)
        # save perm for pairing check
        np.save(ckpt_dir / f"perm_epoch{epoch:02d}.npy", perm)
        n_updates = 0
        loss_sum = 0.0
        t0 = time.time()
        for start in range(0, N_FIT, BATCH):
            idx = perm[start:start+BATCH]
            # keep tail batch of 6
            xb = torch.from_numpy(X_fit[idx]).to(device)
            yb = torch.from_numpy(y_fit[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            yhat, v, b, g, r = pipe(xb)
            loss = loss_fn(yhat, yb, g)
            if not torch.isfinite(loss):
                save_json(out_dir / "nonfinite_loss.json", {"epoch": epoch, "step": n_updates, "loss": str(loss)})
                raise RuntimeError("non-finite loss")
            loss.backward()
            # check grads finite
            for p in pipe.cnn.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError("non-finite grad")
            opt.step()
            # check weights finite
            for p in pipe.cnn.parameters():
                if not torch.isfinite(p).all():
                    raise RuntimeError("non-finite weight")
            loss_sum += float(loss.detach().cpu())
            n_updates += 1
        assert n_updates == UPDATES_PER_EPOCH, n_updates
        val_score, pred, m, rec_im = validate_imsnr(pipe, X_val, y_val, device, records)
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss_mean": loss_sum / n_updates,
            "val_ImSNR_record_equal": val_score,
            "val_ImSNR_window_mean": float(np.mean(m["ImSNR"])),
            "seconds": time.time() - t0,
            "updates": n_updates,
        }
        epoch_rows.append(row)
        log(f"epoch {epoch:02d} lr={lr:.6f} loss={row['train_loss_mean']:.6f} valImSNR={val_score:.6f} s={row['seconds']:.1f}")
        # selection: higher better; tie -> earlier epoch
        if val_score > best_score + 1e-15:
            best_score = val_score
            best_epoch = epoch
            torch.save({
                "model": pipe.cnn.state_dict(),
                "epoch": epoch,
                "score": best_score,
                "family": family,
                "seed": seed,
            }, best_path)
            np.save(out_dir / "best_pred_val.npy", np.ascontiguousarray(pred.astype(np.float32)))
        # resume checkpoint after each epoch
        torch.save({
            "model": pipe.cnn.state_dict(),
            "opt": opt.state_dict(),
            "next_epoch": epoch + 1,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "epoch_rows": epoch_rows,
        }, resume_path)
        with (out_dir / "epoch_table.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
            w.writeheader(); w.writerows(epoch_rows)

    # finalize best
    # proper hash of best weights
    sd = torch.load(best_path, map_location="cpu")["model"]
    # rebuild for digest
    tmp = LightUNet(); tmp.load_state_dict(sd)
    best_digest = state_digest(tmp)
    # copy best to weights/
    (root / "weights").mkdir(exist_ok=True)
    wpath = root / "weights" / f"seed{seed}_{family}_best.pt"
    torch.save(sd, wpath)
    meta = {
        "family": family, "seed": seed, "best_epoch": best_epoch, "best_score": best_score,
        "init_sha256": init_hash, "best_weight_sha256": best_digest,
        "n_epochs": EPOCHS, "updates_total": EPOCHS * UPDATES_PER_EPOCH,
        "device": str(device),
    }
    save_json(out_dir / "train_meta.json", meta)
    save_json(root / "weights" / f"seed{seed}_{family}_best.sha256.json", {"sha256": best_digest, **meta})
    log(f"DONE best_epoch={best_epoch} best_score={best_score:.8f} sha={best_digest[:16]}")
    return meta

if __name__ == "__main__":
    root = Path(sys.argv[1])
    family = sys.argv[2]
    seed = int(sys.argv[3])
    train_one(root, family, seed)
