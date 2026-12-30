"""Export the EMA denoiser of a training checkpoint as `denoiser.safetensors` + `config.json`
(optimiser state and the online weights are dropped).

    python export_weights.py runs/modaliff-L/model-400000.pt checkpoints/modaliff-L \
        --text-autoencoder runs/text_ae/s2/final

With --text-autoencoder the inference files of a text-autoencoder checkpoint are copied to
<out_dir>/text_autoencoder (the layout of the released model repo), so
`Modaliff.from_pretrained(out_dir)` needs no other path.
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import save_file

from modaliff.pipeline import load_denoiser


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("out_dir")
    p.add_argument("--preset", help="model size, for checkpoints that do not store their config")
    p.add_argument("--text-autoencoder", help="text-autoencoder checkpoint directory to bundle")
    p.add_argument("--text-autoencoder-name", default="text_autoencoder", help="its subdirectory name")
    args = p.parse_args()

    denoiser, config = load_denoiser(args.checkpoint, {"preset": args.preset} if args.preset else None)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in denoiser.state_dict().items()}, str(out / "denoiser.safetensors"))
    keep = ("preset", "objective", "beta_schedule", "scheduler", "role_based_pe", "use_attr_emb",
            "seq_level_adaln", "lora_r", "lora_alpha")
    (out / "config.json").write_text(json.dumps({k: config[k] for k in keep}, indent=2))
    print(f"wrote {out}/denoiser.safetensors ({sum(v.numel() for v in denoiser.state_dict().values()):,} values)")
    if args.text_autoencoder:
        src, dst = Path(args.text_autoencoder), out / args.text_autoencoder_name
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("resampler.pt", "input_proj.pt", "projector.pt"):
            shutil.copy2(src / name, dst / name)
        shutil.copytree(src / "decoder_lora", dst / "decoder_lora", dirs_exist_ok=True)
        cfg = json.loads((src / "config.json").read_text()) if (src / "config.json").exists() else {}
        cfg.pop("recipe", None)          # training paths and hyperparameters are not needed for inference
        (dst / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"copied the text autoencoder to {dst}")


if __name__ == "__main__":
    main()
