"""
Generate high-density upgrade SFT data using `agy` (Gemini 4 Hydrogen Medium):
  1. Core-entity grounded Q&A strictly from major Wikipedia/Gemini pretrain `train` passages
  2. Multi-entity relational & synthesis reasoning (cross-topic connections, cause-effect chains)
  3. Core MCU cast, directors & comic creators Q&As
  4. Hard contrastive off-topic distractors (non-Marvel entities, books, DC, code, capitals)

Resumable: appends unique records to data/raw/sft/*.jsonl.
Usage: .venv\\Scripts\\python scripts/gen_upgrade_sft.py --workers 6
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import subprocess

MODEL = "Gemini 4 Hydrogen (Medium)"

CORE_ENTITIES = (
    "iron man", "tony stark", "captain america", "steve rogers", "thor", "asgard", "loki", "hela",
    "hulk", "bruce banner", "black widow", "natasha romanoff", "hawkeye", "clint barton", "spider-man", "peter parker",
    "black panther", "t'challa", "wakanda", "vibranium", "doctor strange", "scarlet witch", "wanda maximoff",
    "vision", "ant-man", "scott lang", "captain marvel", "carol danvers", "thanos", "infinity",
    "ultron", "doctor doom", "fantastic four", "wolverine", "deadpool", "professor x", "magneto", "x-men",
    "guardians of the galaxy", "daredevil", "nick fury", "avengers", "endgame", "civil war", "ragnarok"
)

RELATIONAL_TOPICS = [
    "How Howard Stark, Wakandan Vibranium, Captain America's shield, and Black Panther's suit are interconnected",
    "Trace the causal chain from Loki's Scepter and the Mind Stone to Ultron, Scarlet Witch, and Vision",
    "How the Sokovia Accords in Captain America: Civil War fractured the Avengers and directly enabled Thanos's victory in Infinity War",
    "How Hank Pym's Pym Particles, Janet van Dyne, Scott Lang, and the Quantum Realm enabled the Endgame Time Heist",
    "Trace how all six Infinity Stones (Space, Mind, Reality, Power, Time, Soul) crossed paths across MCU films",
    "How Odin, Hela, Thor, Loki, Mjolnir, and Stormbreaker connect through Asgard's hidden conquest history",
    "How the 2015 Secret Wars comic run, Incursions, Doctor Doom, and Reed Richards connect to Avengers: Doomsday",
    "Compare and trace the evolution of Tony Stark's AIs: J.A.R.V.I.S., F.R.I.D.A.Y., Ultron, Vision, and E.D.I.T.H.",
    "How WandaVision, Agatha Harkness, the Darkhold, and Doctor Strange in the Multiverse of Madness form one continuous arc",
    "How Spider-Man: No Way Home connects Tom Holland, Tobey Maguire, Andrew Garfield, and Doctor Strange's spell",
    "How Weapon X, Adamantium, Stryker, Wolverine, and Deadpool relate in X-Men/Marvel lore",
    "How Nick Fury, Carol Danvers (Captain Marvel), the Tesseract, and the Avengers Initiative are linked in the 1990s MCU",
    "How T'Challa, Killmonger, N'Jobu, and Shuri represent conflicting philosophies for Wakanda and Vibranium",
    "How Bucky Barnes (Winter Soldier) connects Steve Rogers, HYDRA, Howard Stark's death, and Wakandan healing",
    "Compare how the Avengers, X-Men, Fantastic Four, and Guardians of the Galaxy differ in origin, structure, and threat scale",
    "How Loki's journey across The Avengers (2012), the TVA, He Who Remains, and the Tree of Time connects to the Multiverse Saga",
    "How Thanos's motivations and methods differ between the 1991 Infinity Gauntlet comic and MCU Infinity War",
    "How Kang variants, the Council of Kangs, and the pivot toward Doctor Doom shape the MCU Multiverse Saga",
    "How street-level heroes (Daredevil, Punisher, Spider-Man) interact with Kingpin compared to cosmic threats",
    "How Captain America passing the shield to Sam Wilson connects Steve Rogers, Bucky Barnes, and John Walker",
    "How Hank Pym and Scott Lang differ from Tony Stark and Bruce Banner in scientific methodology and Marvel lore",
    "How Talokan (Namor) and Wakanda (Shuri/T'Challa) serve as parallel hidden Vibranium nations in Wakanda Forever",
    "How Gamora, Nebula, and Thanos form a tragic family dynamic across Guardians of the Galaxy, Infinity War, and Endgame",
    "How the Ancient One, Baron Mordo, Wong, and Doctor Strange uphold and challenge the rules of the Mystic Arts",
    "How Stan Lee, Jack Kirby, and Steve Ditko's 1960s comic creations laid the foundation for the modern MCU",
]

CAST_AND_CREATOR_TOPICS = [
    "MCU Phase 1-3 core Avengers actors: Robert Downey Jr. (Iron Man), Chris Evans (Captain America), Chris Hemsworth (Thor), Scarlett Johansson (Black Widow), Mark Ruffalo (Hulk), Jeremy Renner (Hawkeye)",
    "MCU Phase 3-5 lead actors: Tom Holland (Spider-Man), Benedict Cumberbatch (Doctor Strange), Elizabeth Olsen (Scarlet Witch), Paul Bettany (Vision), Tom Hiddleston (Loki), Chadwick Boseman & Letitia Wright (Black Panther)",
    "MCU cosmic & mutant actors: Chris Pratt (Star-Lord), Zoe Saldana (Gamora), Josh Brolin (Thanos), Ryan Reynolds (Deadpool), Hugh Jackman (Wolverine), Paul Rudd (Ant-Man), Brie Larson (Captain Marvel), Samuel L. Jackson (Nick Fury)",
    "MCU villains & street-level cast: Charlie Cox (Daredevil), Vincent D'Onofrio (Kingpin), Cate Blanchett (Hela), Michael B. Jordan (Killmonger), Robert Downey Jr. (Doctor Doom in Doomsday), Willem Dafoe (Green Goblin)",
    "MCU key directors & creators: Jon Favreau (Iron Man), Joss Whedon (Avengers), Anthony and Joe Russo (Winter Soldier, Civil War, Infinity War, Endgame, Doomsday), James Gunn (Guardians), Taika Waititi (Thor: Ragnarok), Ryan Coogler (Black Panther)",
    "Marvel Comics legendary creators: Stan Lee, Jack Kirby, Steve Ditko, Chris Claremont, Rob Liefeld & Fabian Nicieza (Deadpool), Jonathan Hickman (Secret Wars 2015), Jim Starlin (Thanos & Infinity Gauntlet)",
    "Core MCU timeline milestones & artifacts: Vibranium (Wakanda/Cap's shield), Adamantium (Wolverine), Mjolnir vs Stormbreaker (forged by Eitri), Quantum Realm (time travel), Westview Hex, TVA & Sacred Timeline",
    "Core MCU plot answers: Tony Stark snapping the Nano Gauntlet in Endgame, Natasha Romanoff sacrificing herself on Vormir for the Soul Stone, Doctor Strange casting the No Way Home spell, Kree brainwashing Captain Marvel",
]

HARD_OFFTOPIC_CATEGORIES = [
    "World capitals, countries, geography, rivers, and mountains (e.g. France, Australia, Japan, Tokyo, Amazon, Everest)",
    "Programming, Python, JavaScript, SQL databases, Git, algorithms, sorting, and linked lists",
    "Cooking, baking sourdough bread, recipes, kitchen ingredients, and restaurant recommendations",
    "DC Comics characters and lore (Batman, Bruce Wayne, Alfred Pennyworth, Superman, Wonder Woman, Joker, Gotham, Metropolis)",
    "Classic literature, novels, famous authors, poems, and historical dates (1984 by George Orwell, Shakespeare, Harry Potter, Lord of the Rings)",
    "Science, physics, chemistry, boiling points, photosynthesis, math equations, and medical advice",
    "Sports, FIFA World Cup, Olympics, cricket, NBA, and music celebrities",
    "Star Wars, Darth Vader, lightsabers, Jedi, Star Trek, anime (Naruto, Goku, Pokemon), and non-Marvel video games",
    "Everyday DIY tasks, changing a flat tire, fixing cars, taxes, stocks, and weather",
]


def run_agy(prompt: str) -> str:
    r = subprocess.run(
        ["agy", "--print", prompt, "--model", MODEL, "--output-format", "text"],
        capture_output=True, text=True, encoding="utf-8", timeout=600,
    )
    if r.returncode != 0:
        print(f"  [agy error rc={r.returncode}]: {r.stderr.strip()[:200]}", flush=True)
    return r.stdout


def extract_json_lines(text: str):
    out = []
    for line in text.splitlines():
        m = re.search(r"\{.*\}", line.strip())
        if not m:
            continue
        try:
            out.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    return out


def sample_core_wiki_gemini(n_wiki=45, n_gemini=25):
    """Sample high-density core Marvel docs ONLY from pretrain train split."""
    wiki_docs, gem_docs = [], []
    for line in open("data/pretrain_docs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["split"] != "train":
            continue
        head = d["text"][:250].lower()
        if not any(k in head for k in CORE_ENTITIES):
            continue
        if d["source"] == "wiki" and 900 <= len(d["text"]) <= 8000:
            wiki_docs.append(d)
        elif d["source"] == "gemini" and 900 <= len(d["text"]) <= 6000:
            gem_docs.append(d)
    rng = random.Random(99)
    rng.shuffle(wiki_docs)
    rng.shuffle(gem_docs)
    return wiki_docs[:n_wiki] + gem_docs[:n_gemini]


def job_core_passage(doc):
    snippet = doc["text"][:2400]
    prompt = f"""Read this verified {doc['continuity']} Marvel article (source: {doc['source']}):
\"\"\"{snippet}\"\"\"

Generate 5 crisp, high-value factual Q&A pairs strictly grounded in this passage.
Focus on key facts: actors, creators, real names, origins, powers, artifacts, movies, or key plot events.
Keep continuity explicit ('in the MCU' vs 'in Marvel Comics') when continuity-specific. Answers: 1-3 natural sentences as F.R.I.D.A.Y.
Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 8 <= len(q) <= 280 and 15 <= len(a) <= 650:
            rows.append({"q": q, "a": a, "source": f"core_{doc['source']}", "continuity": doc["continuity"]})
    return doc["id"], rows


def job_relational(topic):
    prompt = f"""Topic: {topic}
Generate 10 thoughtful analytical Q&A pairs that draw clear connections and relationships across these Marvel elements.
Mix phrasing styles: 'How do X and Y connect?', 'Trace the link between...', 'Why did X lead to Y?', 'Compare X and Y'.
Answers must be 2-3 clear, factual, insightful sentences as F.R.I.D.A.Y., explicitly naming the connecting entities and continuity (MCU vs Comics).
Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 10 <= len(q) <= 280 and 25 <= len(a) <= 700:
            rows.append({"q": q, "a": a, "source": "curated_relational", "continuity": "mixed"})
    return topic, rows


def job_cast_creator(topic):
    prompt = f"""Facts to cover: {topic}
Generate 20 diverse factual Q&A pairs covering EVERY entity in the list above with varied natural phrasings (e.g. 'Who portrays X?', 'Which actor plays X?', 'Who created X?', 'What is X made of?').
IMPORTANT: Every answer MUST be 1-2 crisp, 100% accurate sentences as F.R.I.D.A.Y., clearly stating the exact actor, creator, or fact name. Never confuse comic creators with MCU actors!
Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 6 <= len(q) <= 260 and 12 <= len(a) <= 500:
            rows.append({"q": q, "a": a, "source": "curated_cast_facts", "continuity": "mixed"})
    return topic, rows


def job_hard_offtopic(cat):
    prompt = f"""Generate 25 diverse user questions/prompts strictly about: {cat}.
They MUST be completely non-Marvel (even if they mention words like 'DC Comics', '1984', 'science', or 'Python').
Mix formal questions, short queries, and casual commands.
Output ONLY JSON Lines (no markdown fences): {{"q": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q = d.get("q", "").strip()
        if 4 <= len(q) <= 260 and "marvel" not in q.lower() and "avengers" not in q.lower():
            rows.append({"q": q})
    return cat, rows


def append_unique(path, records, key_fn):
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(key_fn(json.loads(line)))
                except Exception:
                    pass
    added = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            k = key_fn(r)
            if k not in seen:
                seen.add(k)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                added += 1
    return added, len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs("data/raw/sft", exist_ok=True)
    os.makedirs("data/raw/offtopic", exist_ok=True)
    qa_key = lambda r: re.sub(r"\W+", " ", r["q"].lower()).strip()

    # 1. Core Wikipedia/Gemini grounded Q&A
    cw_path = "data/raw/sft/core_wiki_grounded.jsonl"
    if not (os.path.exists(cw_path) and os.path.getsize(cw_path) > 0):
        docs = sample_core_wiki_gemini(45, 25)
        print(f"[1/4] Core Wiki/Gemini grounded Q&A ({len(docs)} docs)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job_core_passage, d) for d in docs]
            for i, fut in enumerate(as_completed(futs), 1):
                _, rows = fut.result()
                if rows:
                    append_unique(cw_path, rows, qa_key)
                if i % 15 == 0 or i == len(docs):
                    print(f"  core passage progress: {i}/{len(docs)}", flush=True)
    else:
        print("[1/4] Core Wiki/Gemini grounded Q&A exists, skipping", flush=True)

    # 2. Relational synthesis Q&A
    rel_path = "data/raw/sft/relational_synthesis.jsonl"
    if not (os.path.exists(rel_path) and os.path.getsize(rel_path) > 0):
        print(f"[2/4] Relational synthesis ({len(RELATIONAL_TOPICS)} topics)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            for i, fut in enumerate(as_completed([ex.submit(job_relational, t) for t in RELATIONAL_TOPICS]), 1):
                _, rows = fut.result()
                if rows:
                    append_unique(rel_path, rows, qa_key)
                if i % 10 == 0 or i == len(RELATIONAL_TOPICS):
                    print(f"  relational progress: {i}/{len(RELATIONAL_TOPICS)}", flush=True)
    else:
        print("[2/4] Relational synthesis exists, skipping", flush=True)

    # 3. Core cast, creators & foundational facts
    cc_path = "data/raw/sft/core_cast_and_facts.jsonl"
    if not (os.path.exists(cc_path) and os.path.getsize(cc_path) > 0):
        print(f"[3/4] Core cast & creators ({len(CAST_AND_CREATOR_TOPICS)} groups)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            all_cc = []
            for _, rows in ex.map(job_cast_creator, CAST_AND_CREATOR_TOPICS):
                all_cc.extend(rows)
            added, tot = append_unique(cc_path, all_cc, qa_key)
            print(f"  -> added {added} cast/creator pairs (total: {tot})", flush=True)
    else:
        print("[3/4] Core cast & creators exists, skipping", flush=True)

    # 4. Hard contrastive off-topic queries
    ho_path = "data/raw/offtopic/hard_contrast_offtopic.jsonl"
    if not (os.path.exists(ho_path) and os.path.getsize(ho_path) > 0):
        print(f"[4/4] Hard off-topic distractors ({len(HARD_OFFTOPIC_CATEGORIES)} categories)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            all_ho = []
            for _, rows in ex.map(job_hard_offtopic, HARD_OFFTOPIC_CATEGORIES):
                all_ho.extend(rows)
            added, tot = append_unique(ho_path, all_ho, qa_key)
            print(f"  -> added {added} hard off-topic queries (total: {tot})", flush=True)
    else:
        print("[4/4] Hard off-topic distractors exist, skipping", flush=True)


if __name__ == "__main__":
    main()
