"""Train a vector SAE with Adam on the same activation cache, steps and batch as the paper's runs.

Fairness check on the paper's TopK baseline (which is trained with Muon, lr 0.03):

    --variant authors    the authors' TopK class, unchanged, with Adam instead of Muon
    --variant standard   seedstab.sae.TopKStd: bias, unit-norm decoder, ReLU before top-k

Reads the cache in the same order as the authors' trainer (shards sorted, chunks of
batch x sequence_length tokens) and stops after `--steps` chunks, so the training tokens are
identical to a default run. The cache's remaining tokens (it is extracted with spare steps)
are never trained on; `--val-chunks` of them are used to report a validation error, which is
what the learning-rate choice is based on. The held-out evaluation set is not touched here.

Saves in the authors' layout (config.json + model.safetensors) plus train_log.json.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import torch
from safetensors.torch import save_model

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path, help="weights root; a folder per run is created")
    ap.add_argument("--variant", required=True, choices=["authors", "standard"])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--d-latent", type=int, default=8192)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-chunks", type=int, default=8)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from autoencoders import Autoencoder
    from autoencoders.utils import Activations

    import seedstab.sae  # noqa: F401

    torch.manual_seed(args.seed)
    cache = Activations(path=args.cache, batch_size=args.batch)
    chunks = iter(cache)
    first, *_ = next(chunks)
    d_model = first.shape[-1]
    kind = {"authors": "topk", "standard": "topk-std"}[args.variant]
    tags = ("adam", f"lr{args.lr:g}", f"seed{args.seed}")
    ae = Autoencoder.from_config(kind, layer=args.layer, d_model=d_model, d_latent=args.d_latent,
                                 k=args.k, hoyer=0.0, tags=tags).to(args.device).float()
    folder = args.out / ae.name
    assert not (folder / "model.safetensors").exists(), f"{folder} already trained"
    if args.variant == "standard":
        with torch.no_grad():
            ae.bias.copy_(first.float().mean(0).to(args.device))

    def error(x):
        recon_sq, cross, target = ae.reconstruction(ae.encode(x), x)
        return ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

    opt = torch.optim.Adam([p for p in ae.parameters() if p.requires_grad], lr=args.lr)
    log, t0, tokens = [], time.time(), 0
    batch = first
    for step in range(args.steps):
        x = batch.to(args.device).float()
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
        loss = error(x)
        assert torch.isfinite(loss), f"step {step}: non-finite loss"
        opt.zero_grad()
        loss.backward()
        if args.variant == "standard":
            ae.project_decoder_grad()
        opt.step()
        if args.variant == "standard":
            ae.normalise_decoder()
        tokens += len(x)
        if step % 64 == 0 or step == args.steps - 1:
            log.append({"step": step, "mse": loss.item()})
        batch, *_ = next(chunks)

    val = []
    with torch.no_grad():
        for _ in range(args.val_chunks):                        # `batch` is the first unseen chunk
            val.append(error(batch.to(args.device).float()).item())
            try:
                batch, *_ = next(chunks)
            except StopIteration:
                break

    folder.mkdir(parents=True, exist_ok=True)
    save_model(ae, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(vars(ae.config), indent=2))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (folder / "train_log.json").write_text(json.dumps({
        "variant": args.variant, "optimizer": "Adam", "lr": args.lr, "warmup": args.warmup, "seed": args.seed,
        "steps": args.steps, "tokens_seen": tokens, "cache": str(args.cache), "dtype": "float32",
        "val_mse_vector": sum(val) / len(val), "val_chunks": len(val), "train_curve": log,
        "seconds": round(time.time() - t0, 1), "commit": commit}, indent=2))
    print(f"{ae.name}: train {log[-1]['mse']:.4f}  val {sum(val) / len(val):.4f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
