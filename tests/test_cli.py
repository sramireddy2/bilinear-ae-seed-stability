"""The command-line scripts run end to end on tiny saved autoencoders."""
import json
import pathlib
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file, save_model

pytest.importorskip("quimb")
from autoencoders import Autoencoder  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _save(ae, folder):
    folder.mkdir(parents=True)
    save_model(ae.float(), str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(vars(ae.config)))
    return folder


def _family(tmp_path, kind, n, **kw):
    """n runs sharing most latents with run 0 (small perturbation), as stand-ins for seeds."""
    torch.manual_seed(0)
    base = Autoencoder.from_config(kind, layer=0, d_model=16, **kw).float()
    out = []
    for i in range(n):
        ae = Autoencoder.from_config(kind, layer=0, d_model=16, tags=(f"seed{i}",), **kw).float()
        ae.load_state_dict(base.state_dict())
        with torch.no_grad():
            for p in ae.parameters():
                p.add_(0.02 * torch.randn_like(p))
        out.append(_save(ae, tmp_path / f"{kind}-seed{i}"))
    return out


def _run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.mark.parametrize("kind,kw", [("composite", dict(d_hidden=32, d_latent=24, tiles=4, hoyer=0.3)),
                                     ("topk", dict(d_latent=24, k=4))])
def test_seed_study_cli(tmp_path, kind, kw):
    runs = _family(tmp_path, kind, 3, **kw)
    extra = ["--spectra"] if kind == "composite" else []
    _run(ROOT / "scripts" / "seed_study.py", "--runs", *runs, "--name", kind, "--out", tmp_path / "out",
         "--nulls", "2", "--device", "cpu", "--subsamples", "2", *extra)
    rec = json.loads((tmp_path / "out" / f"{kind}.json").read_text())
    assert rec["n_runs"] == 3 and rec["absolute_cosine"] == (kind != "topk")
    row = [r for r in rec["result"]["stability"] if r["theta"] == 0.7][0]
    assert row["stable"]["mean"] > 0.9                          # perturbed copies: nearly all latents reappear
    assert all(g["paper_eq5"] > 0.9 for g in rec["result"]["global_similarity"])
    null_names = {"composite": {"untrained_dense", "untrained_masked"}, "topk": {"untrained"}}[kind]
    assert set(rec["nulls"]) == null_names
    for null in rec["nulls"].values():                          # unrelated inits: far fewer matches
        nrow = [r for r in null["stability"] if r["theta"] == 0.7][0]
        assert nrow["stable"]["mean"] < row["stable"]["mean"]
    assert {"stability_mutual", "redundancy"} <= set(rec["result"])
    _run(ROOT / "scripts" / "seed_study.py", "--runs", *runs, "--name", f"{kind}_centered", "--out", tmp_path / "out",
         "--device", "cpu", "--subsamples", "2", "--center")
    crec = json.loads((tmp_path / "out" / f"{kind}_centered.json").read_text())
    assert crec["centered"] and [r for r in crec["result"]["stability"] if r["theta"] == 0.7][0]["stable"]["mean"] > 0.9
    t = load_file(str(tmp_path / "out" / f"{kind}.safetensors"))
    assert t["best_match/run0"].shape == (2, 24)
    if kind == "composite":
        assert t["form_effective_rank/run0"].shape == (24,)


def test_eval_recon_cli(tmp_path):
    torch.manual_seed(0)
    acts = torch.randn(600, 16)
    ev = tmp_path / "eval"
    ev.mkdir()
    save_file({"acts": acts}, str(ev / "eval.safetensors"))
    (ev / "manifest.json").write_text(json.dumps({"total_tokens": 600}))
    for kind, kw in (("composite", dict(d_hidden=32, d_latent=24, tiles=4, hoyer=0.3)), ("topk", dict(d_latent=24, k=4))):
        ae = _family(tmp_path, kind, 1, **kw)[0]
        _run(ROOT / "scripts" / "eval_recon.py", "--ae", ae, "--eval", ev, "--out", tmp_path / f"{kind}.json",
             "--batch", "256", "--device", "cpu", "--save-tensors")
        m = json.loads((tmp_path / f"{kind}.json").read_text())["metrics"]
        if kind == "composite":
            assert m["crosscheck"]["abs_diff"] < 1e-4
            assert m["nmse_product_symmetrised_decoder"]["mean"] <= m["nmse_product_as_trained"]["mean"] + 1e-6
        else:
            assert m["l0"]["mean"] == 4


def _fake_cache(path, d=16, seq_len=8, steps=60, batch=4):
    """A cache in the authors' format holding sparse-dictionary data (so an SAE can learn it)."""
    from autoencoders.utils import write_shards
    g = torch.Generator().manual_seed(0)
    atoms = torch.nn.functional.normalize(torch.randn(40, d, generator=g), dim=1)

    def source():
        i = 0
        while True:
            n = batch * seq_len
            codes = torch.zeros(n, 40)
            codes.scatter_(1, torch.randint(0, 40, (n, 3), generator=g), torch.rand(n, 3, generator=g) + 0.5)
            yield (codes @ atoms + 2.0).float(), torch.full((n,), i, dtype=torch.int32), torch.arange(n, dtype=torch.int32)
            i += 1
    write_shards(path, source(), meta={"model_name": "fake", "layer": 0, "hook": "mlp", "dataset_name": "fake",
                                       "dataset_subset": "fake", "sequence_length": seq_len},
                 steps=steps, seed=0, shard_size=batch * seq_len * 10)
    return path


@pytest.mark.parametrize("variant", ["authors", "standard"])
def test_train_sae_cli(tmp_path, variant):
    cache = _fake_cache(tmp_path / "cache")
    out = _run(ROOT / "scripts" / "train_sae.py", "--cache", cache, "--out", tmp_path / "w", "--variant", variant,
               "--k", "3", "--d-latent", "64", "--lr", "0.003", "--steps", "40", "--batch", "4", "--warmup", "5",
               "--val-chunks", "4", "--layer", "0", "--device", "cpu")
    folder = next((tmp_path / "w").iterdir())
    log = json.loads((folder / "train_log.json").read_text())
    assert log["tokens_seen"] == 40 * 4 * 8 and log["val_chunks"] == 4
    assert log["train_curve"][-1]["mse"] < 0.8 * log["train_curve"][0]["mse"], out
    import seedstab.sae  # noqa: F401
    ae = Autoencoder.from_path(folder)
    if variant == "standard":
        assert torch.allclose(ae.decoder.weight.norm(dim=0), torch.ones(64), atol=1e-4)
        assert ae.bias.abs().mean() > 0.5                       # initialised near the data mean (about 2)
    # the scoring script loads both variants
    ev = tmp_path / "eval"
    ev.mkdir()
    from autoencoders.utils import Activations
    acts, *_ = next(iter(Activations(path=cache, batch_size=4)))
    save_file({"acts": acts}, str(ev / "eval.safetensors"))
    (ev / "manifest.json").write_text("{}")
    _run(ROOT / "scripts" / "eval_recon.py", "--ae", folder, "--eval", ev, "--out", tmp_path / "m.json", "--device", "cpu")
    m = json.loads((tmp_path / "m.json").read_text())["metrics"]
    assert m["l0"]["mean"] <= 3 and m["nmse_vector"]["mean"] < 0.5


def test_plots_cli(tmp_path):
    """The figure script reads the study records the seed study writes."""
    pytest.importorskip("matplotlib")
    for kind, kw in (("composite", dict(d_hidden=32, d_latent=24, tiles=4, hoyer=0.3)), ("topk", dict(d_latent=24, k=4))):
        runs = _family(tmp_path, kind, 3, **kw)
        _run(ROOT / "scripts" / "seed_study.py", "--runs", *runs, "--name", kind, "--out", tmp_path / "runs" / "seed_study",
             "--nulls", "2", "--device", "cpu", "--subsamples", "2", "--thetas", "0.9", "0.999")
    _run(ROOT / "scripts" / "plots.py", tmp_path / "runs", tmp_path / "figures")
    made = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert {"stability_vs_threshold.png", "global_similarity.png"} <= made


@pytest.mark.parametrize("kind,kw", [("composite", dict(d_hidden=32, d_latent=24, tiles=4, hoyer=0.3)),
                                     ("topk", dict(d_latent=24, k=4))])
def test_examples_cli(tmp_path, kind, kw, monkeypatch):
    """Top-activating tokens: the reported token is where the chosen latent is largest."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    runs = _family(tmp_path, kind, 3, **kw)
    _run(ROOT / "scripts" / "seed_study.py", "--runs", *runs, "--name", kind, "--out", tmp_path / "study",
         "--device", "cpu", "--subsamples", "2", "--thetas", "0.9")
    torch.manual_seed(1)
    n_seq, t = 20, 12
    seqs = torch.randint(0, 1000, (n_seq, t))
    acts = torch.randn(n_seq * (t - 1), 16).float()
    ev = tmp_path / "eval"
    ev.mkdir()
    save_file({"acts": acts, "seq_idx": torch.arange(n_seq).repeat_interleave(t - 1).int(),
               "pos": torch.arange(1, t).repeat(n_seq).int()}, str(ev / "eval.safetensors"))
    save_file({"sequences": seqs.int()}, str(ev / "sequences.safetensors"))
    (ev / "manifest.json").write_text(json.dumps({"model_name": "none/none"}))
    out = tmp_path / "examples.md"
    _run(ROOT / "scripts" / "examples.py", "--study", tmp_path / "study" / kind, "--ae", runs[0], "--eval", ev,
         "--theta", "0.9", "--n", "3", "--top", "2", "--context", "3", "--out", out, "--device", "cpu")
    text = out.read_text(encoding="utf-8")
    assert text.count("### Latent") == 3                       # stable set only: nothing is unstable here
    # recompute the first listed latent's top token by hand
    i = int(text.split("### Latent ")[1].split()[0])
    ae = Autoencoder.from_path(runs[0]).float()
    with torch.no_grad():
        z = ae.encode(acts)[:, i] + (ae.offset[i] if kind == "composite" else 0)
    top = int(z.argmax())
    s, q = top // (t - 1), top % (t - 1) + 1
    assert f"**[[{int(seqs[s, q])}]]**" in text.split("### Latent ")[1]


def test_duplicates_cli(tmp_path):
    """A composite model in which latent 1 is a copy of latent 0 with the opposite sign and
    latent 2 a positive copy: the script finds one group of three and the negative pairs."""
    torch.manual_seed(0)
    ae = Autoencoder.from_config("composite", layer=0, d_model=16, d_hidden=32, d_latent=24, tiles=4, hoyer=0.3).float()
    with torch.no_grad():
        ae.down.weight.copy_(torch.randn_like(ae.down.weight))
        ae.down.weight[1] = -2.0 * ae.down.weight[0]
        ae.down.weight[2] = 0.5 * ae.down.weight[0]
    folder = _save(ae, tmp_path / "composite-dup")
    _run(ROOT / "scripts" / "duplicates.py", "--runs", folder, "--out", tmp_path / "dup.json", "--device", "cpu")
    r = json.loads((tmp_path / "dup.json").read_text())["runs"][0]
    lv = r["levels"]["0.95"]
    assert lv["groups"] == 22 and lv["largest_group"] == 3
    assert abs(lv["has_duplicate"] - 3 / 24) < 1e-9
    assert abs(lv["negative_among_duplicate_pairs"] - 4 / 6) < 1e-9      # ordered pairs (0,1),(1,0),(1,2),(2,1) of 6
    assert lv["same_top_unit_among_duplicates"] == 1.0
    # identity cosine against explicit forms
    from seedstab.forms import Bilinear, explicit_forms
    W = explicit_forms(Bilinear.from_ae(ae)).double()
    W = (W + W.transpose(1, 2)) / 2
    direct = (torch.einsum("kii->k", W) / (W.flatten(1).norm(dim=1) * 16 ** 0.5)).abs()
    assert abs(torch.quantile(direct, 0.5).item() - r["abs_cosine_with_identity_quantiles"]["0.5"]) < 1e-5


@pytest.mark.parametrize("kind,kw", [("composite", dict(d_hidden=32, d_latent=24, tiles=4, hoyer=0.3)),
                                     ("topk", dict(d_latent=24, k=4))])
def test_ablate_sets_cli(tmp_path, kind, kw):
    """In a family of perturbed copies every latent is stable, so keeping the stable set is
    the full model and dropping it leaves nothing (error exactly 1). The full-model error
    equals a direct computation."""
    runs = _family(tmp_path, kind, 3, **kw)
    _run(ROOT / "scripts" / "seed_study.py", "--runs", *runs, "--name", kind, "--out", tmp_path / "study",
         "--device", "cpu", "--subsamples", "2", "--thetas", "0.9")
    torch.manual_seed(1)
    acts = torch.randn(300, 16).float()
    ev = tmp_path / "eval"
    ev.mkdir()
    save_file({"acts": acts}, str(ev / "eval.safetensors"))
    _run(ROOT / "scripts" / "ablate_sets.py", "--study", tmp_path / "study" / kind, "--ae", runs[0], "--eval", ev,
         "--thetas", "0.9", "--out", tmp_path / "abl.json", "--device", "cpu", "--draws", "2")
    r = json.loads((tmp_path / "abl.json").read_text())
    t = r["table"]
    assert t["0.9/keep/stable"]["latents"] == 24
    assert abs(t["0.9/keep/stable"]["nmse_product"] - r["full"]["nmse_product"]) < 1e-9
    assert abs(t["0.9/drop/stable"]["nmse_product"] - 1.0) < 1e-6
    assert abs(t["0.9/keep/unstable"]["nmse_product"] - 1.0) < 1e-6          # empty set
    ae = Autoencoder.from_path(runs[0]).float()
    with torch.no_grad():
        if kind == "topk":
            xh = ae.decoder(ae.encode(acts))
            direct = ((torch.einsum("ni,nj->nij", xh, xh) - torch.einsum("ni,nj->nij", acts, acts)).square().sum((1, 2))
                      / acts.square().sum(1).square()).mean().item()
        else:
            from seedstab.forms import Bilinear, explicit_forms
            W = explicit_forms(Bilinear.from_ae(ae))                         # (k, d, d), as trained
            if W.shape[-1] != 16:
                pytest.skip("explicit forms unavailable")
            z = ae.encode(acts)
            Xh = torch.einsum("nk,kij->nij", z, W)
            X = torch.einsum("ni,nj->nij", acts, acts)
            direct = ((Xh - X).square().sum((1, 2)) / acts.square().sum(1).square()).mean().item()
    assert abs(direct - r["full"]["nmse_product"]) < 1e-4


def test_filter_eval_drops_exactly_the_shared_sequences(tmp_path):
    """Held-out sequences that also sit in a training cache are removed, with their tokens,
    and the remaining tokens still point at the right sequence."""
    import json
    import subprocess
    import sys

    import torch
    from safetensors.torch import load_file, save_file

    g = torch.Generator().manual_seed(0)
    seqs = torch.randint(0, 1000, (6, 5), generator=g, dtype=torch.int32)
    seq_idx = torch.arange(6, dtype=torch.int32).repeat_interleave(4)          # 4 tokens kept per sequence
    pos = torch.arange(1, 5, dtype=torch.int32).repeat(6)
    acts = seq_idx[:, None].float() * 10 + pos[:, None].float() + torch.zeros(24, 3)
    ev, cache = tmp_path / "ev", tmp_path / "cache"
    ev.mkdir(); cache.mkdir()
    save_file({"acts": acts, "seq_idx": seq_idx, "pos": pos}, str(ev / "eval.safetensors"))
    save_file({"sequences": seqs}, str(ev / "sequences.safetensors"))
    (ev / "manifest.json").write_text(json.dumps({"n_sequences": 6, "total_tokens": 24}))
    other = torch.randint(0, 1000, (4, 5), generator=g, dtype=torch.int32)
    save_file({"sequences": torch.cat([other, seqs[[1, 4]]])}, str(cache / "sequences.safetensors"))

    root = pathlib.Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "filter_eval.py"), "--eval", str(ev), "--exclude", str(cache),
                        "--out", str(tmp_path / "out"), "--min-tokens", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = load_file(str(tmp_path / "out" / "eval.safetensors"))
    kept = load_file(str(tmp_path / "out" / "sequences.safetensors"))["sequences"]
    assert torch.equal(kept, seqs[[0, 2, 3, 5]])
    assert out["acts"].shape[0] == 16
    original = torch.tensor([0, 2, 3, 5])[out["seq_idx"].long()]              # new index -> original sequence
    assert torch.equal(out["acts"][:, 0], original.float() * 10 + out["pos"].float())
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["n_sequences"] == 4 and m["total_tokens"] == 16 and m["sequences_dropped_as_training_here"] == 2
