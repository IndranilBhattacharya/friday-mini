"""
Clean, deduplicate, tag metadata, and build leakage-free stratified train/val splits for pretraining.
Reads raw files in data/raw/pretrain/*.txt and produces:
  - data/pretrain_docs.jsonl       (cleaned docs with id, group_id, source, continuity, split, text)
  - data/pretrain.txt              (all cleaned docs, one per line, for tokenizer compatibility)
  - data/pretrain_train.bin        (uint16 token ids for train split)
  - data/pretrain_val.bin          (uint16 token ids for val split)
  - data/pretrain_manifest.json    (tokenizer SHA256, data SHA256, dedup & split counts)
"""
from collections import defaultdict
import glob
import hashlib
import json
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenization.tokenizer import Tok


FANDOM_COMIC_LABELS = re.compile(
    r"\b(?:Featured Characters|Supporting Characters|Antagonists|Other Characters|"
    r"Races and Species|Realities|Locations|Items|Vehicles):\s*",
    re.IGNORECASE,
)
WIKI_TRAILING_SECS = re.compile(
    r"\s*==\s*(?:References|External links|Further reading|See also|Notes|Citations|Bibliography)\s*==.*$",
    re.IGNORECASE,
)
WIKI_HEADERS = re.compile(r"\s*={2,5}\s*[^=]{1,80}\s*={2,5}\s*")
BRACKET_CITES = re.compile(r"\[(?:\d+|edit|citation needed)\]", re.IGNORECASE)
URLS = re.compile(r"https?://\S+")


def clean_doc(text: str, source: str) -> str:
    """Remove boilerplate, wiki markup, empty Fandom issue headers, and stray citations."""
    t = text
    if source == "wiki":
        t = WIKI_TRAILING_SECS.sub("", t)
        t = WIKI_HEADERS.sub(" ", t)
    elif source == "fandom_comics":
        t = FANDOM_COMIC_LABELS.sub(" ", t)
        # Drop boilerplate lines like "Gallery" or "References" stubs at end
        t = re.sub(r"\s*Appearing in\s+\"[^\"]+\"\s*", " ", t)
    elif source == "fandom_mcu":
        t = re.sub(r"\s*(?:Gallery|References|External Links)\s*$", "", t)
    t = BRACKET_CITES.sub("", t)
    t = URLS.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def infer_continuity(text: str, source: str) -> str:
    """Preserve continuity tag ('mcu', 'comics', or 'mixed') on each document."""
    if source == "fandom_mcu":
        return "mcu"
    if source == "fandom_comics":
        return "comics"
    head = text[:500].lower()
    is_mcu = any(k in head for k in ("marvel cinematic universe", "mcu", "superhero film", "television series", "disney+"))
    is_comics = any(k in head for k in ("marvel comics", "comic book", "superhero team appearing in american comic", "created by stan lee", "issue #"))
    if is_mcu and not is_comics:
        return "mcu"
    if is_comics and not is_mcu:
        return "comics"
    return "mixed"


def _shingles(words: list[str], k: int = 6) -> set[str]:
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _sampled_shingles(words: list[str], k: int = 6, max_samples: int = 24) -> list[str]:
    if len(words) < k:
        return []
    n = len(words) - k + 1
    step = max(1, n // max_samples)
    return [" ".join(words[i : i + k]) for i in range(0, n, step)][:max_samples]


def _doc_title_key(text: str) -> str:
    """Rough entity/article stem from the opening phrase so cross-source articles group together."""
    head = text[:120]
    m = re.match(r"^([A-Z0-9][A-Za-z0-9'’:\-\.\s]{2,45}?)(?:\s+(?:is|was|are|were|also|,|\())", head)
    if m:
        key = re.sub(r"\W+", " ", m.group(1).lower()).strip()
        if len(key) >= 4:
            return key
    return ""


def build_pretrain_corpus(val_frac: float = 0.025, seed: int = 42):
    os.makedirs("data", exist_ok=True)
    raw_files = sorted(glob.glob("data/raw/pretrain/*.txt"))
    exact_seen = set()
    cleaned_docs = []
    stats = {"raw_lines": 0, "too_short_after_clean": 0, "exact_dups": 0, "near_dups": 0}

    for f in raw_files:
        bn = os.path.basename(f)
        if bn == "fandom_marvelcinematicuniverse.txt":
            source = "fandom_mcu"
        elif bn == "fandom_marvel.txt":
            source = "fandom_comics"
        elif bn == "wiki.txt":
            source = "wiki"
        else:
            source = "gemini"

        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if len(line) <= 500:
                    continue
                stats["raw_lines"] += 1
                cleaned = clean_doc(line, source)
                if len(cleaned) <= 500:
                    stats["too_short_after_clean"] += 1
                    continue
                norm = re.sub(r"\W+", " ", cleaned.lower()).strip()
                h = hashlib.md5(norm.encode("utf-8")).hexdigest()
                if h in exact_seen:
                    stats["exact_dups"] += 1
                    continue
                exact_seen.add(h)
                words = norm.split()
                cleaned_docs.append({
                    "source": source,
                    "continuity": infer_continuity(cleaned, source),
                    "text": cleaned,
                    "words": words,
                    "samples": _sampled_shingles(words),
                    "title_key": _doc_title_key(cleaned),
                })

    # Near-duplicate filtering & clustering via sampled 6-gram buckets + exact Jaccard verification
    buckets = defaultdict(list)
    for idx, d in enumerate(cleaned_docs):
        for sh in d["samples"]:
            buckets[sh].append(idx)

    parent = list(range(len(cleaned_docs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Also group documents with matching opening entity title key
    title_groups = defaultdict(list)
    for idx, d in enumerate(cleaned_docs):
        if d["title_key"]:
            title_groups[d["title_key"]].append(idx)
    for idxs in title_groups.values():
        if 1 < len(idxs) <= 25:
            for j in idxs[1:]:
                union(idxs[0], j)

    # Candidate near-dup pairs sharing >= 3 sampled 6-word shingles
    pair_hits = defaultdict(int)
    for idxs in buckets.values():
        if 1 < len(idxs) <= 15:
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    pair_hits[(idxs[a], idxs[b])] += 1

    dropped = set()
    shingle_cache = {}

    def get_sh(i):
        if i not in shingle_cache:
            shingle_cache[i] = _shingles(cleaned_docs[i]["words"])
        return shingle_cache[i]

    for (i, j), hits in pair_hits.items():
        if hits < 3 or i in dropped or j in dropped:
            continue
        si, sj = get_sh(i), get_sh(j)
        if not si or not sj:
            continue
        inter = len(si & sj)
        jaccard = inter / max(1, len(si | sj))
        overlap_min = inter / max(1, min(len(si), len(sj)))
        if jaccard >= 0.70 or overlap_min >= 0.80:
            # Drop shorter doc
            drop_idx = j if len(cleaned_docs[i]["text"]) >= len(cleaned_docs[j]["text"]) else i
            dropped.add(drop_idx)
            stats["near_dups"] += 1
        elif jaccard >= 0.25 or overlap_min >= 0.35:
            # Related docs stay in same split group so they never straddle train/val
            union(i, j)

    kept_indices = [i for i in range(len(cleaned_docs)) if i not in dropped]

    # Group kept documents by union-find root and stratify val split across (source, continuity)
    groups = defaultdict(list)
    for i in kept_indices:
        groups[find(i)].append(i)

    strata = defaultdict(list)
    for gid, idxs in groups.items():
        # Primary stratum of group = largest doc's (source, continuity)
        rep = max(idxs, key=lambda idx: len(cleaned_docs[idx]["text"]))
        strata[(cleaned_docs[rep]["source"], cleaned_docs[rep]["continuity"])].append(gid)

    rng = random.Random(seed)
    val_groups = set()
    for key, gids in sorted(strata.items()):
        rng.shuffle(gids)
        n_val = max(1, round(len(gids) * val_frac)) if len(gids) >= 10 else 0
        for gid in gids[:n_val]:
            val_groups.add(gid)

    tok = Tok()
    train_ids, val_ids = [], []
    split_counts = defaultdict(int)
    source_split_counts = defaultdict(int)

    docs_out = []
    with open("data/pretrain_docs.jsonl", "w", encoding="utf-8") as f_docs, \
         open("data/pretrain.txt", "w", encoding="utf-8") as f_txt:
        for out_id, i in enumerate(kept_indices):
            d = cleaned_docs[i]
            gid = find(i)
            split = "val" if gid in val_groups else "train"
            rec = {
                "id": out_id,
                "group_id": gid,
                "source": d["source"],
                "continuity": d["continuity"],
                "split": split,
                "text": d["text"],
            }
            f_docs.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_txt.write(d["text"] + "\n")
            enc = [tok.bos] + tok.encode(d["text"]) + [tok.eos]
            if split == "val":
                val_ids.extend(enc)
            else:
                train_ids.extend(enc)
            split_counts[split] += 1
            source_split_counts[f"{split}:{d['source']}:{d['continuity']}"] += 1

    train_arr = np.array(train_ids, dtype=np.uint16)
    val_arr = np.array(val_ids, dtype=np.uint16)
    train_arr.tofile("data/pretrain_train.bin")
    val_arr.tofile("data/pretrain_val.bin")

    manifest = {
        "tok_sha256": tok.sha256,
        "vocab_size": tok.vocab_size,
        "stats": stats,
        "kept_docs": len(kept_indices),
        "unique_groups": len(groups),
        "val_groups": len(val_groups),
        "split_docs": dict(split_counts),
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
        "source_continuity_counts": dict(sorted(source_split_counts.items())),
    }
    with open("data/pretrain_manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build_pretrain_corpus()
