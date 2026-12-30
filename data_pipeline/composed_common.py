"""Shared definitions for the composed-pair pipeline (paper Sec. "Caption-Based Finetuning").

A composed training example for `X^i + X^j -> X^k` joins a primary sample (mod1, txt1) and a partner
sample (mod2, txt2) whose captions are merged by an instruction-tuned LLM into one caption txt12.

    mode         primary (mod1, txt1)            partner (mod2, txt2)
    img_img      LAION (image_clip, caption)     LAION (image_clip, caption)
    audio_audio  AudioCaps (audio_clap, caption) AudioCaps (audio_clap, caption)
    img_audio    LAION (image_clip, caption)     AudioCaps (audio_clap, caption)

Pairs are kept when the caption similarity lies in [gamma_min, gamma_max] (paper: [0.4, 0.8]).

Samples are identified by the relative path of their caption-latent file inside its text dir
(e.g. "00012_00003/000000123.pt" for LAION, "<youtube_id>_<start>.pt" for AudioCaps); the same relative
path locates the sample's modality latent in the corresponding modality dir. Captions are read from the
"text" field of the caption-latent files, so no other manifest is needed.
"""
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple

import torch


@dataclass
class ModeConfig:
    name: str
    partner_mod_key: str   # key of the partner latent in the pair file: 'img2' (CLIP 768) | 'audio2' (CLAP 512)
    same_source: bool      # primary and partner drawn from the same pool
    save_txt2: bool        # store the partner caption latent (img_audio only)
    desc_a: str            # LLM prompt wording for the primary / partner caption and the composite
    desc_b: str
    label_a: str
    label_b: str
    target: str


MODES = {
    "img_img": ModeConfig("img_img", "img2", True, False,
                          "visual scene", "visual scene", "SCENE A", "SCENE B", "a single image"),
    "audio_audio": ModeConfig("audio_audio", "audio2", True, False,
                              "sound", "sound", "SOUND A", "SOUND B", "a single sound recording"),
    "img_audio": ModeConfig("img_audio", "audio2", False, True,
                            "visual scene", "sound", "IMAGE", "AUDIO", "a single image"),
}


def add_mode_args(parser, mod_dirs: bool = False):
    """--mode and the text (and optionally modality) latent dirs of the primary / partner pools.
    For same-source modes the partner dirs default to the primary dirs."""
    parser.add_argument("--mode", required=True, choices=list(MODES))
    parser.add_argument("--primary-txt-dir", required=True,
                        help="Caption latents of the primary pool (LAION caption_qwen3 for img_*, "
                             "AudioCaps caption_qwen3 for audio_audio).")
    parser.add_argument("--partner-txt-dir", default=None,
                        help="Caption latents of the partner pool (AudioCaps caption_qwen3 for img_audio; "
                             "defaults to --primary-txt-dir for same-source modes).")
    if mod_dirs:
        parser.add_argument("--primary-mod-dir", required=True,
                            help="Modality latents of the primary pool (LAION image_clip or AudioCaps audio_clap).")
        parser.add_argument("--partner-mod-dir", default=None,
                            help="Modality latents of the partner pool (AudioCaps audio_clap for img_audio; "
                                 "defaults to --primary-mod-dir for same-source modes).")


def resolve_mode(parser, args) -> ModeConfig:
    cfg = MODES[args.mode]
    for side in ("txt", "mod"):
        if not hasattr(args, f"partner_{side}_dir"):
            continue
        if getattr(args, f"partner_{side}_dir") is None:
            if not cfg.same_source:
                parser.error(f"--partner-{side}-dir is required for --mode {cfg.name}")
            setattr(args, f"partner_{side}_dir", getattr(args, f"primary_{side}_dir"))
    return cfg


def shard_of(rel: str, num_shards: int) -> int:
    """Deterministic shard id of a relative path (md5, stable across processes)."""
    return int(hashlib.md5(rel.encode()).hexdigest(), 16) % num_shards


def load_caption_first(path: Path) -> str:
    """First caption string of a caption-latent file (used for similarity, judging and composing)."""
    captions = torch.load(path, map_location="cpu", weights_only=True)["text"]
    if isinstance(captions, list):
        return str(captions[0]).strip() if captions else ""
    return str(captions).strip()


def load_text_latent(path: Path) -> torch.Tensor:
    """Caption latent -> (32, 256) float32; one caption is picked at random if several are stored."""
    lat = torch.load(path, map_location="cpu", weights_only=True)["latent"]
    if lat.ndim == 3:
        lat = lat[random.randrange(lat.size(0))]
    return lat.float()


def load_modality_latent(path: Path) -> torch.Tensor:
    """CLIP image (768,) or CLAP audio (512,) latent -> float32, leading (1, D) unwrapped."""
    x = torch.load(path, map_location="cpu", weights_only=True)
    if x.ndim == 2 and x.size(0) == 1:
        x = x.squeeze(0)
    return x.float()


def iter_rel_captions(txt_dir, num_shards: int = 1, shard_id: int = 0) -> Iterator[Tuple[str, str]]:
    """Yield (relative path, first caption) for every caption-latent file under txt_dir, streaming the
    directory walk (filesystem order). With num_shards > 1 only paths hashed to shard_id are kept."""
    txt_dir = Path(txt_dir)
    for p in txt_dir.rglob("*.pt"):
        rel = str(p.relative_to(txt_dir))
        if num_shards > 1 and shard_of(rel, num_shards) != shard_id:
            continue
        try:
            cap = load_caption_first(p)
        except Exception as e:  # noqa: BLE001 - unreadable file
            print(f"  [skip] {rel}: {e}")
            continue
        if cap:
            yield rel, cap


def collect_rel_captions(txt_dir, max_files: int = 0, num_shards: int = 1,
                         shard_id: int = 0) -> Tuple[List[str], List[str]]:
    """(relative paths, captions), optionally capped at max_files (0 = all)."""
    rels, caps = [], []
    for rel, cap in iter_rel_captions(txt_dir, num_shards, shard_id):
        rels.append(rel)
        caps.append(cap)
        if max_files and len(rels) >= max_files:
            break
    return rels, caps
