#!/usr/bin/env python3
"""Composed pairs, step 1: retrieve candidate (primary, partner) pairs inside a caption-similarity band.

Every partner caption is embedded with a sentence-embedding model (all-MiniLM-L6-v2, L2-normalised) and
indexed with FAISS (inner product = cosine similarity). For each primary caption the --top-k nearest
partners are retrieved and those with  gamma_min <= sim <= gamma_max  are kept, at most --max-matches per
primary (nearest first; a sample is never paired with itself in same-source modes).

Output: one jsonl line per candidate
    {"primary_rel", "partner_rel", "cap_i", "cap_j", "sim"}

The partner index is stored in --store-dir (index.faiss + metadata.jsonl) and reused if present. For a
sharded run, build it once with --build-store-only, then run every --shard-id against the same store
(primaries are split by a hash of their relative path).

    python -m data_pipeline.match_pairs --mode img_audio --primary-txt-dir <laion>/caption_qwen3 \
        --partner-txt-dir <audiocaps>/caption_qwen3 --store-dir <work>/store_img_audio \
        --num-shards 8 --shard-id 0 --max-primary 40000 --out <work>/candidates_img_audio_0.jsonl
"""
import argparse
import json
from pathlib import Path

from data_pipeline.composed_common import add_mode_args, collect_rel_captions, resolve_mode


class PartnerIndex:
    """FAISS index over L2-normalised caption embeddings plus per-vector {"rel", "text"} metadata."""

    def __init__(self, store_dir, dim, index_type, ivf_nlist, nprobe):
        import faiss

        self.faiss = faiss
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path, self.meta_path = self.dir / "index.faiss", self.dir / "metadata.jsonl"
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, encoding="utf-8") as f:
                self.meta = [json.loads(line) for line in f if line.strip()]
            assert self.index.ntotal == len(self.meta), "index / metadata size mismatch"
        else:
            if index_type == "Flat":
                self.index = faiss.IndexFlatIP(dim)
            else:
                self.index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, ivf_nlist, faiss.METRIC_INNER_PRODUCT)
            self.meta = []
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe

    def __len__(self):
        return self.index.ntotal

    def add(self, emb, meta):
        import numpy as np

        emb = np.ascontiguousarray(emb, dtype=np.float32)
        if not self.index.is_trained:
            self.index.train(emb)
        self.index.add(emb)
        self.meta.extend(meta)

    def save(self):
        self.faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def search_band(self, queries, lo, hi, top_k):
        """Per query: [(sim, meta), ...] with lo <= sim <= hi, in descending similarity."""
        import numpy as np

        scores, idx = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), min(top_k, len(self)))
        return [[(float(s), self.meta[i]) for s, i in zip(row_s, row_i) if i >= 0 and lo <= float(s) <= hi]
                for row_s, row_i in zip(scores, idx)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_mode_args(p)
    p.add_argument("--gamma-min", type=float, default=0.4, help="Lower similarity bound (paper: 0.4).")
    p.add_argument("--gamma-max", type=float, default=0.8, help="Upper similarity bound (paper: 0.8).")
    p.add_argument("--max-matches", type=int, default=3, help="Max in-band partners kept per primary.")
    p.add_argument("--top-k", type=int, default=256, help="Neighbours retrieved per primary before band filtering.")
    p.add_argument("--store-dir", required=True, help="Where the partner index is saved / loaded.")
    p.add_argument("--build-store-only", action="store_true", help="Build and save the partner index, then exit.")
    p.add_argument("--index-type", default="IVF", choices=("Flat", "IVF"))
    p.add_argument("--ivf-nlist", type=int, default=1024)
    p.add_argument("--nprobe", type=int, default=1, help="IVF cells searched per query (FAISS default 1).")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--embed-batch-size", type=int, default=256)
    p.add_argument("--query-batch-size", type=int, default=4096)
    p.add_argument("--max-primary", type=int, default=0,
                   help="Cap on primaries per shard, first N in directory-walk order (0 = all).")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--out", default=None, help="Output candidates jsonl (required unless --build-store-only).")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    cfg = resolve_mode(p, args)
    if not args.build_store_only and not args.out:
        p.error("--out is required unless --build-store-only")
    lo, hi = args.gamma_min, args.gamma_max

    import torch
    from sentence_transformers import SentenceTransformer

    device = args.device if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(args.embed_model, device=device)

    def embed(texts, progress):
        return embedder.encode(texts, batch_size=args.embed_batch_size, show_progress_bar=progress,
                               normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    store = PartnerIndex(args.store_dir, embedder.get_sentence_embedding_dimension(),
                         args.index_type, args.ivf_nlist, args.nprobe)
    if len(store) == 0:
        rels, caps = collect_rel_captions(args.partner_txt_dir)
        print(f"[match] indexing {len(rels)} partner captions")
        store.add(embed(caps, True), [{"rel": r, "text": c} for r, c in zip(rels, caps)])
        store.save()
    print(f"[match] partner index: {len(store)} vectors in {args.store_dir}")
    if args.build_store_only:
        return

    prim_rels, prim_caps = collect_rel_captions(args.primary_txt_dir, args.max_primary,
                                                args.num_shards, args.shard_id)
    print(f"[match] mode={cfg.name} band=[{lo}, {hi}] primaries={len(prim_rels)} "
          f"(shard {args.shard_id}/{args.num_shards})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_pairs = n_matched = 0
    with open(out, "w", encoding="utf-8") as f:
        for s in range(0, len(prim_rels), args.query_batch_size):
            rels, caps = prim_rels[s:s + args.query_batch_size], prim_caps[s:s + args.query_batch_size]
            for rel, cap, band in zip(rels, caps, store.search_band(embed(caps, False), lo, hi, args.top_k)):
                kept = 0
                for sim, meta in band:
                    if cfg.same_source and meta["rel"] == rel:
                        continue
                    f.write(json.dumps({"primary_rel": rel, "partner_rel": meta["rel"], "cap_i": cap,
                                        "cap_j": meta["text"], "sim": round(sim, 6)}, ensure_ascii=False) + "\n")
                    kept += 1
                    if kept >= args.max_matches:
                        break
                n_pairs += kept
                n_matched += kept > 0
    print(f"[match] wrote {n_pairs} candidates ({n_matched} primaries matched) -> {out}")


if __name__ == "__main__":
    main()
