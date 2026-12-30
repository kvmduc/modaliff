"""Training datasets over pre-extracted latents (see data_pipeline/ for how they are built).

Latent files are single `.pt` files:
  image   CLIP image embedding, (768,) or (1, 768)
  audio   CLAP audio embedding, (512,) or (1, 512)
  text    Qwen3 text-autoencoder latent, (32, 256), or a stack (K, 32, 256) of K captions of
          the same item (one is drawn at random per fetch), optionally wrapped as
          {"latent": ..., "text": [...]}

  ImageTextAudioDataset   image-text pairs (LAION-Aesthetics) + audio-text pairs (AudioCaps)
  LatentPairDataset       stem-matched pairs from two directories (VGGSound image-audio,
                          extra image-text pairs)
  ComposedPairsDataset    composed multi-condition pairs for finetuning (Eq. 13)
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

IMAGE_KEYS = ("image_embeds", "emb", "embedding", "clip", "clip_image")
AUDIO_KEYS = ("clap", "embedding", "emb", "audio_embed")
TEXT_KEYS = ("text_embeds", "latent", "emb", "embedding", "clip", "clip_text")


def list_latents(root) -> List[str]:
    """All .pt/.pth files under `root`, sorted, recursively."""
    out = []
    for dirpath, _, files in os.walk(root):
        out += [os.path.join(dirpath, f) for f in files if f.rsplit(".", 1)[-1].lower() in ("pt", "pth")]
    return sorted(out)


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _unwrap(x, keys):
    if isinstance(x, dict):
        for k in keys:
            if k in x:
                return x[k]
    return x


def vector_latent(x, keys) -> torch.Tensor:
    """(D,) or (1, D) -> (D,)."""
    x = _unwrap(x, keys)
    if not torch.is_tensor(x):
        raise RuntimeError(f"unsupported latent type {type(x)}")
    return x.squeeze(0) if x.ndim == 2 and x.size(0) == 1 else x


def text_stack(x) -> torch.Tensor:
    """Unwrap a text latent file, keeping a (K, 32, 256) caption stack intact."""
    x = _unwrap(x, TEXT_KEYS)
    if not torch.is_tensor(x):
        raise RuntimeError(f"unsupported text latent type {type(x)}")
    return x


def pick_caption(x: torch.Tensor) -> torch.Tensor:
    """(K, L, C) -> one random (L, C); (L, C) passes through."""
    return x[random.randrange(x.size(0))] if x.ndim == 3 else x


def _finite(*ts) -> bool:
    return all(torch.isfinite(t).all() for t in ts)


def load_many(fn, items, desc: str, workers: int = 32) -> list:
    """[fn(x) for x in items] with a thread pool (file loading is I/O bound), in order."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, items, chunksize=256), total=len(items), desc=desc, mininterval=30))


class PackedText:
    """Caption stacks of varying K as one flat (sum K, L, C) tensor + offsets.

    `get(i)` returns what `pick_caption(stack_i)` returns, with the same use of `random`
    (a draw only for items stored as a (K, L, C) stack)."""

    def __init__(self, flat: torch.Tensor, offsets: torch.Tensor, is_stack: torch.Tensor):
        self.flat, self.offsets, self.is_stack = flat, offsets, is_stack

    @classmethod
    def from_list(cls, stacks: List[torch.Tensor]) -> "PackedText":
        is_stack = torch.tensor([t.ndim == 3 for t in stacks], dtype=torch.bool)
        rows = [t if t.ndim == 3 else t.unsqueeze(0) for t in stacks]
        offsets = torch.zeros(len(rows) + 1, dtype=torch.long)
        offsets[1:] = torch.tensor([r.size(0) for r in rows], dtype=torch.long).cumsum(0)
        flat = torch.cat(rows) if rows else torch.zeros(0, 32, 256, dtype=torch.float16)
        return cls(flat, offsets, is_stack)

    def state(self) -> dict:
        return {"flat": self.flat, "offsets": self.offsets, "is_stack": self.is_stack}

    def __len__(self):
        return self.offsets.numel() - 1

    def get(self, i: int) -> torch.Tensor:
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.flat[s + random.randrange(e - s)] if self.is_stack[i] else self.flat[s]


def save_cache(path, obj: dict):
    """Atomic torch.save (tmp + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_cache(path, sources: List[str]) -> dict:
    """Memory-mapped load of a packed cache (DDP ranks share one page-cache copy). Raises if it was
    built from a different file list."""
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if obj.get("sources") != sources:
        raise RuntimeError(f"{path} was built from a different set of latent files; delete it and rebuild")
    return obj


def _strip_ext(rel: str) -> str:
    return rel[:-len(Path(rel).suffix)] if Path(rel).suffix in (".pt", ".pth") else rel


class ImageTextAudioDataset(Dataset):
    """Image-text pairs matched by relative path, plus audio-caption pairs matched by stem.

    Item i returns (image, image_caption, audio, audio_caption): the image-text pair i and the
    audio-text pair i mod #audio. Each step trains one route, so the two halves are independent.
    `exclude` drops image-text pairs by relative path (with or without the .pt suffix), e.g. a held-out
    validation set; `num_image_text` > 0 then keeps a fixed random subset of that many pairs (paper: 800K).
    `cache_in_ram` packs every latent into a few tensors; with `cache_file` the packed cache is saved
    there once and memory-mapped afterwards.
    """

    def __init__(self, image_dir, text_dir, audio_dir, audio_text_dir, cache_in_ram=False, max_samples=0,
                 num_image_text=0, exclude=None, cache_file=None):
        self.image_dir, self.text_dir = image_dir, text_dir
        img = {os.path.relpath(p, image_dir): p for p in list_latents(image_dir)}
        txt = {os.path.relpath(p, text_dir): p for p in list_latents(text_dir)}
        common = sorted(set(img) & set(txt))
        if exclude:
            drop = {_strip_ext(e.strip()) for e in exclude if e.strip()}
            n0 = len(common)
            common = [r for r in common if _strip_ext(r) not in drop]
            print(f"[ImageTextAudioDataset] excluded {n0 - len(common)} of {len(drop)} listed image-text pairs")
        if 0 < num_image_text < len(common):
            common = sorted(random.Random(0).sample(common, num_image_text))
        self.img_paths = [img[r] for r in common]
        self.txt_paths = [txt[r] for r in common]

        aud = {Path(p).stem: p for p in list_latents(audio_dir)}
        cap = {Path(p).stem: p for p in list_latents(audio_text_dir)}
        stems = sorted(set(aud) & set(cap))
        self.aud_paths = [aud[s] for s in stems]
        self.cap_paths = [cap[s] for s in stems]
        print(f"[ImageTextAudioDataset] {len(common)} image-text pairs, {len(stems)} audio-text pairs")

        if max_samples > 0:
            self.img_paths, self.txt_paths = self.img_paths[:max_samples], self.txt_paths[:max_samples]
            self.aud_paths, self.cap_paths = self.aud_paths[:max_samples], self.cap_paths[:max_samples]

        self.cache_in_ram = cache_in_ram or cache_file is not None
        self._cache = None
        if self.cache_in_ram:
            sources = self.img_paths + self.txt_paths + self.aud_paths + self.cap_paths
            if cache_file is not None and os.path.exists(cache_file):
                c = load_cache(cache_file, sources)
                self._cache = (c["image"], PackedText(**c["text"]), c["audio"], PackedText(**c["audio_text"]))
                print(f"[ImageTextAudioDataset] loaded cache {cache_file}: {len(c['image'])} image-text, "
                      f"{len(c['audio'])} audio-text")
            else:
                self._build_cache()
                if cache_file is not None:
                    img_c, txt_c, aud_c, cap_c = self._cache
                    save_cache(cache_file, {"sources": sources, "image": img_c, "text": txt_c.state(),
                                            "audio": aud_c, "audio_text": cap_c.state()})
                    print(f"[ImageTextAudioDataset] saved cache {cache_file}")

    def _build_cache(self):
        def it(pair):
            i, t = vector_latent(load_pt(pair[0]), IMAGE_KEYS).half(), text_stack(load_pt(pair[1])).half()
            return (i, t) if _finite(i, t) else None

        def at(pair):
            a, c = vector_latent(load_pt(pair[0]), AUDIO_KEYS).half(), text_stack(load_pt(pair[1])).half()
            return (a, c) if _finite(a, c) else None

        img_txt = [x for x in load_many(it, list(zip(self.img_paths, self.txt_paths)), "caching image-text") if x]
        aud_cap = [x for x in load_many(at, list(zip(self.aud_paths, self.cap_paths)), "caching audio-text") if x]
        stack = lambda xs, d: torch.stack(xs) if xs else torch.zeros(0, d, dtype=torch.float16)  # noqa: E731
        self._cache = (stack([i for i, _ in img_txt], 768), PackedText.from_list([t for _, t in img_txt]),
                       stack([a for a, _ in aud_cap], 512), PackedText.from_list([c for _, c in aud_cap]))
        print(f"[ImageTextAudioDataset] cached {len(img_txt)} image-text, {len(aud_cap)} audio-text "
              f"(non-finite latents skipped)")

    def __len__(self):
        return len(self._cache[0]) if self._cache else len(self.img_paths)

    def __getitem__(self, i):
        if self._cache:
            img_c, txt_c, aud_c, cap_c = self._cache
            j = i % len(aud_c)
            return img_c[i], txt_c.get(i), aud_c[j], cap_c.get(j).half()
        j = i % len(self.aud_paths)
        image = vector_latent(load_pt(self.img_paths[i]), IMAGE_KEYS)
        text = pick_caption(text_stack(load_pt(self.txt_paths[i])))
        audio = vector_latent(load_pt(self.aud_paths[j]), AUDIO_KEYS).half()
        audio_text = pick_caption(text_stack(load_pt(self.cap_paths[j]))).half()
        return image, text, audio, audio_text


class LatentPairDataset(Dataset):
    """Stem-matched pairs `a_dir/<stem>.pt` <-> `b_dir/<stem>.pt`, returned as float tensors.

    kinds: latent kind of each side, "image" | "audio" | "text" (text draws one caption).
    Used for VGGSound image-audio pairs (A<->I routes) and extra image-text pairs that only
    feed the text->image route. `cache_in_ram` / `cache_file` as in ImageTextAudioDataset.
    """

    def __init__(self, a_dir, b_dir, kinds=("image", "audio"), cache_in_ram=False, max_samples=0, cache_file=None):
        a = {Path(p).stem: p for p in list_latents(a_dir)}
        b = {Path(p).stem: p for p in list_latents(b_dir)}
        stems = sorted(set(a) & set(b))
        if max_samples > 0:
            stems = stems[:max_samples]
        print(f"[LatentPairDataset] {len(a)} / {len(b)} files in {a_dir} / {b_dir}, {len(stems)} pairs")
        self.paths = [(a[s], b[s]) for s in stems]
        self.kinds = kinds
        self.cache_in_ram = cache_in_ram or cache_file is not None
        self._cache = None
        if self.cache_in_ram:
            sources = [p for pair in self.paths for p in pair]
            if cache_file is not None and os.path.exists(cache_file):
                c = load_cache(cache_file, sources)
                self._cache = [self._side(c["a"], kinds[0]), self._side(c["b"], kinds[1])]
                print(f"[LatentPairDataset] loaded cache {cache_file}: {len(self)} pairs")
            else:
                def load(pair):
                    x, y = self._raw(pair[0], kinds[0]), self._raw(pair[1], kinds[1])
                    return (x.half(), y.half()) if _finite(x, y) else None

                kept = [x for x in load_many(load, self.paths, "caching pairs") if x]
                sides = [self._pack([p[k] for p in kept], kinds[k]) for k in (0, 1)]
                self._cache = [self._side(s, k) for s, k in zip(sides, kinds)]
                print(f"[LatentPairDataset] cached {len(kept)} pairs (non-finite skipped)")
                if cache_file is not None:
                    save_cache(cache_file, {"sources": sources, "a": sides[0], "b": sides[1]})
                    print(f"[LatentPairDataset] saved cache {cache_file}")

    @staticmethod
    def _pack(xs, kind):
        if kind == "text":
            return PackedText.from_list(xs).state()
        return torch.stack(xs) if xs else torch.zeros(0, 768 if kind == "image" else 512, dtype=torch.float16)

    @staticmethod
    def _side(packed, kind):
        return PackedText(**packed) if kind == "text" else packed

    @staticmethod
    def _raw(path, kind):
        x = load_pt(path)
        if kind == "text":
            return text_stack(x)
        return vector_latent(x, IMAGE_KEYS if kind == "image" else AUDIO_KEYS)

    def _final(self, x, kind):
        return (pick_caption(x) if kind == "text" else x).float()

    def __len__(self):
        return len(self._cache[1]) if self._cache is not None else len(self.paths)

    def __getitem__(self, i):
        if self._cache is not None:
            x, y = (c.get(i) if isinstance(c, PackedText) else c[i] for c in self._cache)
            return x.float(), y.float()
        x, y = (self._raw(p, k) for p, k in zip(self.paths[i], self.kinds))
        return self._final(x, self.kinds[0]), self._final(y, self.kinds[1])


class ComposedPairsDataset(Dataset):
    """Composed multi-condition pairs written by data_pipeline/ (see its README).

    `pairs_dir/metadata.json` gives the mode and the latent directories of the primary item;
    `pairs_dir/<rel>.pt` holds the partner condition and the composed caption latent `txt12`
    (one (32, 256) latent or a stack of composed-caption versions, one drawn per fetch). The
    primary item's caption (`txt1`) and image/audio latent are read from the primary
    directories at the same relative path.

      img_img      {img1, txt1, img2, txt12}                 (T+I)->I
      audio_audio  {audio1, txt1, audio2, txt12}             (T+A)->A
      img_audio    {img1, txt1, audio2, txt2, txt12}         (T+A)->I, (T+I)->A, (I+A)->T
    """

    MODES = ("img_img", "audio_audio", "img_audio")

    def __init__(self, pairs_dir, txt_dir=None, mod_dir=None, cache_in_ram=False, max_samples=0):
        self.pairs_dir = Path(pairs_dir)
        meta_path = self.pairs_dir / "metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.mode = meta.get("mode")
        if self.mode not in self.MODES:
            raise ValueError(f"{meta_path}: 'mode' must be one of {self.MODES}, got {self.mode!r}")
        txt_dir = txt_dir or meta.get("primary_txt_dir")
        mod_dir = mod_dir or meta.get("primary_mod_dir")
        if txt_dir is None or mod_dir is None:
            raise ValueError("primary text / modality latent directories are not in metadata.json; "
                             "pass txt_dir= and mod_dir=")
        self.txt_dir, self.mod_dir = Path(txt_dir), Path(mod_dir)
        self.partner_key = meta.get("partner_mod_key") or ("img2" if self.mode == "img_img" else "audio2")

        self.rel_paths = [os.path.relpath(p, self.pairs_dir) for p in list_latents(self.pairs_dir)]
        if max_samples > 0:
            self.rel_paths = self.rel_paths[:max_samples]
        print(f"[ComposedPairsDataset] mode={self.mode}, {len(self.rel_paths)} pairs")

        self.cache_in_ram = cache_in_ram
        self._cache: Optional[list] = None
        if cache_in_ram:
            cache, kept = [], []
            for rel in tqdm(self.rel_paths, desc="caching composed pairs"):
                item = self._load(rel, keep_versions=True)
                if _finite(*item.values()):
                    cache.append({k: v.half() for k, v in item.items()})
                    kept.append(rel)
            self._cache, self.rel_paths = cache, kept
            print(f"[ComposedPairsDataset] cached {len(cache)} pairs (non-finite skipped)")

    def _load(self, rel: str, keep_versions: bool = False) -> Dict[str, torch.Tensor]:
        txt1 = pick_caption(text_stack(load_pt(self.txt_dir / rel))).float()
        pair = load_pt(self.pairs_dir / rel)
        txt12 = pair["txt12"].float() if keep_versions else pick_caption(text_stack(pair["txt12"])).float()
        partner = pair[self.partner_key]
        primary = load_pt(self.mod_dir / rel)
        if self.mode == "img_img":
            return {"img1": vector_latent(primary, IMAGE_KEYS).float(), "txt1": txt1,
                    "img2": vector_latent(partner, IMAGE_KEYS).float(), "txt12": txt12}
        if self.mode == "audio_audio":
            return {"audio1": vector_latent(primary, AUDIO_KEYS).float(), "txt1": txt1,
                    "audio2": vector_latent(partner, AUDIO_KEYS).float(), "txt12": txt12}
        return {"img1": vector_latent(primary, IMAGE_KEYS).float(), "txt1": txt1,
                "audio2": vector_latent(partner, AUDIO_KEYS).float(), "txt2": pair["txt2"].float(),
                "txt12": txt12}

    def __len__(self):
        return len(self._cache) if self._cache is not None else len(self.rel_paths)

    def __getitem__(self, i):
        if self._cache is None:
            return self._load(self.rel_paths[i])
        out = {k: v.float() for k, v in self._cache[i].items()}
        out["txt12"] = pick_caption(out["txt12"])
        return out
