"""
Build core-upweighted pretraining binary (data/pretrain_train.bin) from cleaned
data/pretrain_docs.jsonl while leaving data/pretrain_val.bin and all val splits
100% untouched for apples-to-apples checkpoint comparison.

Upweights clean high-accuracy Gemini (6x core / 3x non-core) and Wikipedia
(3x core / 1x non-core) prose over bulk Fandom issue stubs while retaining
all core Fandom MCU/Comics articles (1x) and a deterministic 35% sample of
non-core Fandom articles.
"""
from collections import Counter
import hashlib
import json
import os
import random
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tokenization.tokenizer import Tok


CORE_TERMS = (
    # Core Avengers & Heroes
    "iron man", "tony stark", "captain america", "steve rogers", "thor", "hulk",
    "bruce banner", "black widow", "natasha romanoff", "hawkeye", "clint barton",
    "spider-man", "peter parker", "doctor strange", "stephen strange",
    "black panther", "t'challa", "wanda maximoff", "scarlet witch", "vision",
    "ant-man", "scott lang", "hank pym", "wasp", "janet van dyne", "hope van dyne",
    "captain marvel", "carol danvers", "falcon", "sam wilson", "winter soldier",
    "bucky barnes", "war machine", "james rhodes", "rhodey",
    # Guardians & Cosmic
    "guardians of the galaxy", "star-lord", "peter quill", "gamora", "drax",
    "rocket raccoon", "groot", "nebula", "mantis", "yondu", "adam warlock",
    "ego", "ronan", "silver surfer", "galactus", "nova", "eternals", "celestial",
    # X-Men, Deadpool & Fantastic Four
    "x-men", "professor x", "charles xavier", "magneto", "erik lehnsherr",
    "wolverine", "logan", "deadpool", "wade wilson", "cyclops", "scott summers",
    "jean grey", "phoenix", "storm", "ororo munroe", "rogue", "mystique",
    "gambit", "nightcrawler", "beast", "iceman", "colossus", "cable",
    "fantastic four", "reed richards", "mister fantastic", "sue storm",
    "invisible woman", "johnny storm", "human torch", "ben grimm", "thing",
    "doctor doom", "victor von doom",
    # Street-level, Phase 4/5 & Supporting
    "daredevil", "matt murdock", "kingpin", "wilson fisk", "punisher", "frank castle",
    "luke cage", "jessica jones", "iron fist", "shang-chi", "moon knight",
    "marc spector", "ms. marvel", "kamala khan", "she-hulk", "jennifer walters",
    "kate bishop", "yelena belova", "nick fury", "maria hill", "phil coulson",
    "peggy carter", "pepper potts", "happy hogan", "aunt may", "uncle ben",
    "mj", "ned leeds", "shuri", "okoye", "mbaku", "namor", "valkyrie",
    "odin", "heimdall", "frigga", "jane foster", "korg", "wong", "ancient one",
    "mordo", "agatha harkness", "america chavez", "miles morales", "gwen stacy",
    # Major Villains
    "thanos", "loki", "ultron", "hela", "killmonger", "red skull",
    "johann schmidt", "baron zemo", "crossbones", "green goblin", "norman osborn",
    "doctor octopus", "otto octavius", "venom", "eddie brock", "carnage",
    "mysterio", "quentin beck", "vulture", "adrian toomes", "electro", "sandman",
    "kang", "gorr", "wenwu", "taskmaster", "abomination", "dormammu", "mephisto",
    "annihilus", "apocalypse", "modok",
    # Teams, Locations, Artifacts & Concepts
    "avengers", "s.h.i.e.l.d.", "hydra", "wakanda", "asgard", "sokovia",
    "vibranium", "adamantium", "uru", "mjolnir", "stormbreaker", "infinity stone",
    "infinity gauntlet", "tesseract", "aether", "eye of agamotto", "pym particle",
    "quantum realm", "multiverse", "snap", "blip", "endgame", "infinity war",
    "civil war", "ragnarok", "secret wars", "house of m", "snap",
    # Actors, Directors & Comic Creators
    "stan lee", "jack kirby", "steve ditko", "chris claremont", "jim starlin",
    "brian michael bendis", "jonathan hickman", "kevin feige", "jon favreau",
    "joss whedon", "russo", "james gunn", "taika waititi", "ryan coogler",
    "sam raimi", "jon watts", "scott derrickson", "chloe zhao", "destin daniel cretton",
    "robert downey", "chris evans", "chris hemsworth", "scarlett johansson",
    "mark ruffalo", "jeremy renner", "tom holland", "andrew garfield",
    "tobey maguire", "benedict cumberbatch", "chadwick boseman", "elizabeth olsen",
    "paul bettany", "paul rudd", "evangeline lilly", "brie larson", "josh brolin",
    "tom hiddleston", "cate blanchett", "michael b. jordan", "samuel l. jackson",
    "ryan reynolds", "hugh jackman", "patrick stewart", "ian mckellen",
    "charlie cox", "vincent d'onofrio", "chris pratt", "zoe saldana", "dave bautista",
    "bradley cooper", "vin diesel", "karen gillan", "don cheadle", "anthony mackie",
    "sebastian stan", "letitia wright", "danai gurira", "benedict wong",
    "tilda swinton", "willem dafoe", "alfred molina", "jake gyllenhaal",
)


def is_core_doc(text: str) -> bool:
    head = text[:450].lower()
    return any(k in head for k in CORE_TERMS)


def doc_weight(source: str, core: bool, text: str) -> int:
    if source == "gemini":
        return 6 if core else 3
    if source == "wiki":
        return 3 if core else 1
    # fandom_mcu / fandom_comics
    if core:
        return 1
    return 1 if (zlib.crc32(text[:200].encode("utf-8")) % 20) < 7 else 0


def build_core_pretrain(seed: int = 42):
    assert os.path.exists("data/pretrain_docs.jsonl"), "Run scripts/clean_pretrain.py first"
    assert os.path.exists("data/pretrain_val.bin"), "Missing data/pretrain_val.bin"
    assert os.path.exists("data/pretrain_manifest.json"), "Missing data/pretrain_manifest.json"

    tok = Tok()
    manifest = json.load(open("data/pretrain_manifest.json", encoding="utf-8"))
    if manifest.get("tok_sha256") != tok.sha256:
        raise RuntimeError("Tokenizer SHA mismatch against pretrain_manifest.json")

    val_size_before = os.path.getsize("data/pretrain_val.bin")
    val_sha_before = hashlib.sha256(open("data/pretrain_val.bin", "rb").read()).hexdigest()

    weighted_docs = []
    source_tok_est = Counter()
    source_doc_copies = Counter()
    skipped_noncore = 0

    for line in open("data/pretrain_docs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["split"] != "train":
            continue
        core = is_core_doc(d["text"])
        w = doc_weight(d["source"], core, d["text"])
        if w == 0:
            skipped_noncore += 1
            continue
        label = f"{d['source']}:{'core' if core else 'noncore'}"
        source_doc_copies[label] += w
        for _ in range(w):
            weighted_docs.append((label, d["text"]))

    rng = random.Random(seed)
    rng.shuffle(weighted_docs)

    train_ids = []
    for label, text in weighted_docs:
        enc = [tok.bos] + tok.encode(text) + [tok.eos]
        train_ids.extend(enc)
        source_tok_est[label] += len(enc)

    train_arr = np.array(train_ids, dtype=np.uint16)
    train_arr.tofile("data/pretrain_train.bin")

    # Verify val split was completely untouched
    val_sha_after = hashlib.sha256(open("data/pretrain_val.bin", "rb").read()).hexdigest()
    assert os.path.getsize("data/pretrain_val.bin") == val_size_before
    assert val_sha_after == val_sha_before

    manifest["train_tokens"] = int(len(train_arr))
    manifest["core_weighted"] = {
        "enabled": True,
        "skipped_noncore_fandom_docs": skipped_noncore,
        "weighted_doc_copies": dict(sorted(source_doc_copies.items())),
        "weighted_tokens_by_tier": dict(sorted(source_tok_est.items())),
        "val_bin_sha256_preserved": val_sha_after,
    }
    with open("data/pretrain_manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(f"Built weighted pretrain_train.bin: {len(train_arr):,} tokens ({len(weighted_docs):,} doc copies, skipped {skipped_noncore} noncore fandom)")
    for k, v in sorted(source_tok_est.items()):
        print(f"  {k:24s}: {v:>10,} toks ({100.0 * v / len(train_arr):5.1f}%)")


if __name__ == "__main__":
    build_core_pretrain()
