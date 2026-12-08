"""
Generate curated, verified, continuity-preserving SFT data using `agy` (Gemini):
  1. Passage-grounded Q&A strictly from `train` split of data/pretrain_docs.jsonl
  2. Continuity-distinction Q&A (Comics vs MCU)
  3. Contrastive & long (4-6 turn) multi-turn dialogues requiring conversation history
  4. Short prompts, aliases, typos, and explicitly labeled Confirmed vs Speculation pairs

Resumable: appends unique records to data/raw/sft/*.jsonl.
Usage: .venv\\Scripts\\python scripts/gen_curated_sft.py --workers 6
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import subprocess

MODEL = "Gemini 4 Hydrogen (Medium)"

CONTINUITY_TOPICS = [
    "Hela's parentage and origin (Loki's daughter in comics vs Odin's firstborn in MCU)",
    "Ultron's creator (Hank Pym in comics vs Tony Stark and Bruce Banner in MCU)",
    "Civil War trigger (Stamford disaster & SHRA in comics vs Sokovia Accords & Bucky in MCU)",
    "Kamala Khan Ms. Marvel origin and powers (Inhuman Terrigenesis polymorph vs Noor/Mutant light constructs)",
    "The Mandarin (comic rings alien tech vs MCU Trevor Slattery and Xu Wenwu)",
    "Aunt May learning Peter Parker's identity (comics vs MCU)",
    "Ego and Peter Quill's father (J'son of Spartax in comics vs Ego the Living Planet in MCU)",
    "Drax the Destroyer's origin and daughter (Arthur Douglas & Moondragon in comics vs alien & Kamaria in MCU)",
    "Thanos's motivation for the Snap (courting Mistress Death in comics vs overpopulation/resources in MCU)",
    "Namor and his kingdom (Atlantis mutant in comics vs Talokan Mesoamerican vibranium in MCU)",
    "Taskmaster (Tony Masters photographic reflexes in comics vs Antonia Dreykov in MCU)",
    "Baron Helmut Zemo (purple-masked Hydra scientist in comics vs Sokovian revenge strategist in MCU)",
    "Ghost (corporate saboteur male in comics vs Ava Starr quantum phasing in MCU)",
    "Ancient One (Yao Tibetan mystic in comics vs Celtic woman in MCU)",
    "Mar-Vell (male Kree warrior in comics vs Dr. Wendy Lawson female Kree scientist in MCU)",
    "Valkyrie (Brunnhilde Asgardian in comics vs Scrapper 142 / Brunnhilde in MCU)",
    "Korg (Kronan warrior from Planet Hulk vs comedic Sakaar friend in MCU)",
    "Mantis (half-Vietnamese celestial Madonna in comics vs Ego's empathic alien ward in MCU)",
    "Skrulls (imperial villains Secret Invasion in comics vs displaced refugees in Captain Marvel MCU)",
    "Adam Warlock (cosmic philosopher / Soul Gem wielder in comics vs premature Sovereign creation in MCU)",
    "Scarlet Witch's origins (Magneto's mutant daughter retconned vs Sokovian orphan / Mind Stone chaos magic in MCU)",
    "M.O.D.O.K. (George Tarleton A.I.M. scientist in comics vs Darren Cross Yellowjacket in MCU)",
    "Janet van Dyne (founding Avenger & Wasp in comics vs trapped 30 years in Quantum Realm in MCU)",
    "Bucky Barnes (teenage WWII sidekick in comics vs Steve's childhood peer in MCU)",
    "Spider-Man's web-shooters and suits (purely self-built mechanical in comics vs Stark-tech suits in MCU)",
]

# Contrastive scenarios: pairs that end with the EXACT SAME final user turn whose answer flips!
CONTRASTIVE_SCENARIOS = [
    ("Steve Rogers (Captain America) in the MCU", "Tony Stark (Iron Man) in the MCU", "Who is his closest best friend?"),
    ("Thor's enchanted hammer Mjolnir", "The axe Stormbreaker forged on Nidavellir", "Who forged it?"),
    ("Hela in Marvel Comics", "Hela in the Marvel Cinematic Universe", "Who is her biological father?"),
    ("Ultron in Marvel Comics", "Ultron in the Marvel Cinematic Universe", "Who created him?"),
    ("Peter Parker (Spider-Man)", "Matt Murdock (Daredevil)", "Who is his most iconic arch-nemesis?"),
    ("Captain America's circular shield", "Wolverine's skeletal claws", "What metal is it made of?"),
    ("Wanda Maximoff (Scarlet Witch) in the MCU", "Vision in the MCU", "Which Infinity Stone gave them their abilities or life?"),
    ("The first Iron Man movie (2008)", "Guardians of the Galaxy (2014)", "Who directed it?"),
    ("Black Panther (T'Challa)", "Thor Odinson", "What kingdom does he rule or come from?"),
    ("Bruce Banner (Hulk)", "Doctor Stephen Strange", "How did he originally gain his powers?"),
    ("Bucky Barnes (Winter Soldier)", "Sam Wilson (Falcon)", "How did he become connected to Steve Rogers?"),
    ("T'Challa in Black Panther (2018)", "Namor in Wakanda Forever", "What vibranium-rich nation does he lead?"),
    ("The Mind Stone", "The Time Stone", "Who guarded or housed it before Thanos took it?"),
    ("Kamala Khan in Marvel Comics", "Kamala Khan in the MCU", "How did she get her powers?"),
    ("Loki in The Avengers (2012)", "Loki at the end of Loki Season 2", "What is his main goal or role?"),
    ("Star-Lord (Peter Quill) in Marvel Comics", "Star-Lord (Peter Quill) in the MCU", "Who is his biological father?"),
    ("Scott Lang (Ant-Man)", "Hank Pym", "What is his connection to Pym Particles?"),
    ("Black Widow (Natasha Romanoff)", "Hawkeye (Clint Barton)", "What happened to them on Vormir in Endgame?"),
    ("Thanos in Marvel Comics", "Thanos in the MCU", "Why did he want to wipe out half of all life?"),
    ("The Avengers Tower in Manhattan", "The Sanctum Sanctorum on Bleecker Street", "Who primarily operates out of it?"),
    ("Magneto (Erik Lehnsherr)", "Charles Xavier (Professor X)", "What is his philosophy on humans and mutants?"),
    ("Carol Danvers (Captain Marvel)", "Monica Rambeau", "How did she get her powers?"),
    ("Venom (Eddie Brock)", "Carnage (Cletus Kasady)", "What makes this symbiote different from the other?"),
    ("J.A.R.V.I.S.", "F.R.I.D.A.Y.", "What happened to this AI in Age of Ultron?"),
    ("The Tesseract", "The Aether", "Which Infinity Stone is actually inside it?"),
]

DEEP_MULTITURN_TOPICS = [
    "Tony Stark's evolution from Mark I to the Mark 85 nano-suit and his Endgame sacrifice",
    "Steve Rogers from Brooklyn 1940s to freezing in ice, Civil War, and returning the Stones",
    "Thor losing Asgard, Mjolnir, forging Stormbreaker, and fighting Gorr",
    "Wanda Maximoff from Sokovia to Westview (WandaVision) and the Darkhold",
    "Loki's journey from villain in Thor/Avengers to TVA agent and God of Stories",
    "Spider-Man's trilogy from Homecoming to Mysterio framing him and Strange's memory spell",
    "Thanos collecting all six Infinity Stones across Infinity War and the Time Heist in Endgame",
    "Doctor Strange's accident, Kamar-Taj training, Dormammu bargain, and the 14 million futures",
    "T'Challa becoming Black Panther, fighting Killmonger, and Wakanda opening to the world",
    "Bruce Banner reconciling his intellect with Hulk into Smart Hulk",
    "The Winter Soldier program, brainwashing of Bucky Barnes, and healing in Wakanda",
    "Guardians of the Galaxy forming on Xandar, Ego, and Rocket's origin in Vol. 3",
    "Mutant history in X-Men: Professor X, Magneto, Wolverine, and Sentinels",
    "Fantastic Four origins, cosmic rays, Doctor Doom, and Galactus with Silver Surfer",
    "Daredevil, Wilson Fisk, and street-level Hell's Kitchen stories",
    "Continuity comparison conversation where the user switches mid-chat between MCU and Marvel Comics",
    "User correcting a misconception mid-chat (e.g. 'Wait, I meant the comic version, not the movie')",
    "Conversation about Iron Man's AIs: J.A.R.V.I.S., F.R.I.D.A.Y., Ultron, and Vision",
    "Conversation tracking Vibranium across Captain America's shield, Black Panther's suit, and Vision",
    "Conversation tracking how the six Infinity Stones moved across MCU movies",
]

SHORT_AND_ALIAS_TOPICS = [
    "Short 1-2 word keyword prompts ('Asgard', 'Vibranium', 'Mjolnir', 'Wakanda', 'Thanos', 'Doctor Doom', 'Hydra', 'SHIELD')",
    "Ambiguous or casual prompts ('Tell me about Asgard', 'tell me about avengers', 'explain spiderman', 'what is infinity war')",
    "Misspelled character/actor names ('chris hemswoth', 'rober downey jr', 'scarlet wich', 'capten america', 'ironman', 'thanoss')",
    "Actor-character lookup prompts ('Who plays Thor?', 'Chris Hemsworth Marvel role', 'Robert Downey Jr MCU character', 'Scarlett Johansson character')",
    "Common superhero nicknames and aliases ('Cap', 'Tony', 'Spidey', 'Wanda', 'Nat', 'Rhodey', 'Bucky', 'Logan', 'Wade', 'Doom')",
]

SPECULATIVE_TOPICS = [
    "Avengers: Doomsday (Robert Downey Jr. cast as Doctor Doom, Russo brothers directing, Multiverse Saga)",
    "Avengers: Secret Wars (upcoming culmination of Phase Six, comic 2015 Battleworld precedent)",
    "The Fantastic Four: First Steps (cast Pedro Pascal, Vanessa Kirby, Joseph Quinn, Ebon Moss-Bachrach, retro-60s setting, Galactus)",
    "Incursions and how collapsing universes could lead into Battleworld",
    "How Loki as God of Stories at the TVA could factor into Doomsday and Secret Wars",
    "How X-Men and mutants from Deadpool & Wolverine / The Marvels post-credits might cross into Secret Wars",
    "Doctor Doom's comic book history with Reed Richards and how the MCU could adapt their rivalry",
    "Spider-Man's MCU future after No Way Home memory wipe and potential Secret Wars role",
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


def sample_passages(n_per_source: dict[str, int]):
    """Pick clean, informative passages ONLY from pretrain train split."""
    by_src = {k: [] for k in n_per_source}
    keywords = ("iron man", "tony stark", "thor", "asgard", "captain america", "steve rogers",
                "spider-man", "peter parker", "hulk", "thanos", "loki", "wanda", "scarlet witch",
                "doctor strange", "black panther", "wakanda", "wakandan", "vibranium", "ultron",
                "vision", "guardians", "wolverine", "x-men", "magneto", "deadpool", "doom",
                "fantastic four", "daredevil", "infinity", "avengers", "shield", "hydra", "bucky")
    with open("data/pretrain_docs.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["split"] != "train":
                continue
            src = d["source"]
            if src not in by_src:
                continue
            txt = d["text"]
            if 700 <= len(txt) <= 5000 and any(kw in txt[:400].lower() for kw in keywords):
                by_src[src].append(d)
    rng = random.Random(2026)
    picked = []
    for src, k in n_per_source.items():
        pool = by_src[src]
        rng.shuffle(pool)
        picked.extend(pool[:k])
    return picked


def job_passage(doc):
    snippet = doc["text"][:2200]
    cont_label = "Marvel Cinematic Universe (MCU)" if doc["continuity"] == "mcu" else (
        "Marvel Comics" if doc["continuity"] == "comics" else "Marvel lore"
    )
    prompt = f"""Read ONLY this verified {cont_label} passage (source: {doc['source']}, continuity: {doc['continuity']}):
\"\"\"{snippet}\"\"\"

Generate 5 factual question-answer pairs strictly answerable from THIS passage alone.
RULES:
- Keep the continuity explicit in the question or answer when continuity-specific (e.g., 'in the MCU' or 'in Marvel Comics').
- Do NOT mix facts from other continuities or outside memory.
- Answers must be 1-3 clear, natural sentences as F.R.I.D.A.Y.
- Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 8 <= len(q) <= 280 and 15 <= len(a) <= 650:
            rows.append({
                "q": q, "a": a,
                "source": doc["source"],
                "continuity": doc["continuity"],
                "passage_group_id": doc["group_id"],
            })
    return doc["id"], rows


def job_continuity(topic):
    prompt = f"""Topic: {topic}
Generate 4 diverse question-answer pairs specifically distinguishing Marvel Comics vs MCU continuity:
- 1 asking strictly about Marvel Comics continuity
- 1 asking strictly about MCU continuity
- 2 asking to compare or clarify the difference between Comics and MCU
Answers must be 1-3 clear sentences as F.R.I.D.A.Y. Never confuse the two continuities.
Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 8 <= len(q) <= 280 and 15 <= len(a) <= 650:
            rows.append({"q": q, "a": a, "source": "curated_continuity", "continuity": "contrast"})
    return topic, rows


def job_contrastive(item):
    ctx_a, ctx_b, final_q = item
    prompt = f"""Create ONE contrastive pair of 3-turn dialogues (two separate JSON objects) where BOTH dialogues end with the EXACT SAME final user question: "{final_q}"
- Dialogue 1 starts about: {ctx_a}
- Dialogue 2 starts about: {ctx_b}
- Turn 2 should ask a natural follow-up about that subject (using pronouns like he/she/it/they), and Turn 3 MUST be the exact final question "{final_q}" whose answer depends completely on Turn 1-2 context!
- Every assistant response is 1-2 accurate Marvel sentences as F.R.I.D.A.Y.
Output ONLY 2 JSON Lines (no markdown fences):
{{"messages": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}, {{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}, {{"role": "user", "content": "{final_q}"}}, {{"role": "assistant", "content": "..."}}]}}"""
    valid = []
    for d in extract_json_lines(run_agy(prompt)):
        msgs = d.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 4 and all(
            m.get("role") == ("user" if i % 2 == 0 else "assistant") and m.get("content", "").strip()
            for i, m in enumerate(msgs)
        ):
            d["source"] = "curated_contrastive"
            valid.append(d)
    return final_q, valid


def job_deep_multiturn(topic):
    prompt = f"""Write 3 rich 4-to-5-turn conversations between a user and F.R.I.D.A.Y. about: {topic}.
RULES:
- Each conversation MUST have 4 or 5 user turns (8 or 10 messages total) exploring details naturally.
- Use pronouns (he/she/they/it/that), follow-ups ('Wait, what happened next?', 'What about in the comics?'), and clear context tracking across turns.
- Keep assistant turns accurate, 2-3 sentences each, so each dialogue is substantial (~350-650 tokens).
Output ONLY JSON Lines (no markdown fences):
{{"messages": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}, ...]}}"""
    valid = []
    for d in extract_json_lines(run_agy(prompt)):
        msgs = d.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 6 and all(
            m.get("role") == ("user" if i % 2 == 0 else "assistant") and m.get("content", "").strip()
            for i, m in enumerate(msgs)
        ):
            d["source"] = "curated_deep_mt"
            valid.append(d)
    return topic, valid


def job_short_alias(topic):
    prompt = f"""Generate 15 diverse Q&A pairs for this user prompt style: {topic}.
IMPORTANT: Even when the user prompt is 1-2 words ('Asgard'), casual ('tell me about avengers'), or misspelled ('chris hemswoth'), F.R.I.D.A.Y. MUST understand the Marvel intent and give a helpful, factual 1-3 sentence Marvel answer—NEVER refuse valid Marvel queries!
Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 2 <= len(q) <= 280 and 15 <= len(a) <= 650:
            rows.append({"q": q, "a": a, "source": "curated_short_alias", "continuity": "mixed"})
    return topic, rows


def job_speculation(topic):
    prompt = f"""Topic: {topic}
Generate 8 thoughtful Q&A pairs about this upcoming Marvel topic or theory.
STRICT RULE: Every answer MUST explicitly separate confirmed facts from speculation using clear labels like:
"Confirmed: <only officially announced cast/title/release/trailers>. Speculation: <comic-book precedent or possibilities clearly marked as unconfirmed conjecture>."
Never state fan theories or unconfirmed plot rumors as confirmed MCU facts!
Output ONLY JSON Lines (no markdown fences): {{"q": "...", "a": "..."}}"""
    rows = []
    for d in extract_json_lines(run_agy(prompt)):
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if 8 <= len(q) <= 280 and 25 <= len(a) <= 750 and ("confirmed:" in a.lower() or "speculation:" in a.lower()):
            rows.append({"q": q, "a": a, "source": "curated_speculation", "continuity": "mcu"})
    return topic, rows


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
    ap.add_argument("--passages", type=int, default=120, help="total grounded passages across wiki/fandom")
    a = ap.parse_args()
    os.makedirs("data/raw/sft", exist_ok=True)

    qa_key = lambda r: re.sub(r"\W+", " ", r["q"].lower()).strip()
    mt_key = lambda r: "|".join(re.sub(r"\W+", " ", m["content"].lower()).strip() for m in r["messages"][:3])

    # 1. Passage-grounded Q&A
    n_mcu = int(a.passages * 0.45)
    n_com = int(a.passages * 0.35)
    n_wik = a.passages - n_mcu - n_com
    docs = sample_passages({"fandom_mcu": n_mcu, "fandom_comics": n_com, "wiki": n_wik})
    pg_path = "data/raw/sft/passage_grounded.jsonl"
    done_groups = set()
    if os.path.exists(pg_path):
        for l in open(pg_path, encoding="utf-8"):
            try:
                done_groups.add(json.loads(l).get("passage_group_id"))
            except Exception:
                pass
    todo_docs = [d for d in docs if d["group_id"] not in done_groups]
    print(f"[1/5] Passage-grounded Q&A: {len(todo_docs)} passages remaining (done groups: {len(done_groups)})", flush=True)
    if todo_docs:
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job_passage, doc) for doc in todo_docs]
            done_cnt = 0
            for fut in as_completed(futs):
                _, rows = fut.result()
                done_cnt += 1
                if rows:
                    added, tot = append_unique(pg_path, rows, qa_key)
                if done_cnt % 15 == 0 or done_cnt == len(todo_docs):
                    print(f"  passage progress: {done_cnt}/{len(todo_docs)}", flush=True)

    # 2. Continuity-distinction pairs
    c_path = "data/raw/sft/continuity_pairs.jsonl"
    if not (os.path.exists(c_path) and os.path.getsize(c_path) > 0):
        print(f"[2/5] Continuity pairs ({len(CONTINUITY_TOPICS)} topics)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            all_rows = []
            for _, rows in ex.map(job_continuity, CONTINUITY_TOPICS):
                all_rows.extend(rows)
            added, tot = append_unique(c_path, all_rows, qa_key)
            print(f"  -> added {added} continuity pairs (total: {tot})", flush=True)
    else:
        print("[2/5] Continuity pairs already exist, skipping", flush=True)

    # 3. Contrastive + deep multi-turn dialogues
    mt_path = "data/raw/sft/multi_turn_rich.jsonl"
    if not (os.path.exists(mt_path) and os.path.getsize(mt_path) > 0):
        print(f"[3/5] Contrastive ({len(CONTRASTIVE_SCENARIOS)} pairs) + Deep Multi-turn ({len(DEEP_MULTITURN_TOPICS)} topics)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            all_mt = []
            for _, rows in ex.map(job_contrastive, CONTRASTIVE_SCENARIOS):
                all_mt.extend(rows)
            for _, rows in ex.map(job_deep_multiturn, DEEP_MULTITURN_TOPICS):
                all_mt.extend(rows)
            added, tot = append_unique(mt_path, all_mt, mt_key)
            print(f"  -> added {added} rich multi-turn dialogues (total: {tot})", flush=True)
    else:
        print("[3/5] Rich multi-turn dialogues already exist, skipping", flush=True)

    # 4. Short prompts, aliases, typos
    sa_path = "data/raw/sft/short_aliases_typos.jsonl"
    if not (os.path.exists(sa_path) and os.path.getsize(sa_path) > 0):
        print(f"[4/5] Short/alias/typo prompts ({len(SHORT_AND_ALIAS_TOPICS)} groups)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            all_sa = []
            for _, rows in ex.map(job_short_alias, SHORT_AND_ALIAS_TOPICS):
                all_sa.extend(rows)
            added, tot = append_unique(sa_path, all_sa, qa_key)
            print(f"  -> added {added} short/alias/typo pairs (total: {tot})", flush=True)
    else:
        print("[4/5] Short/alias/typo prompts already exist, skipping", flush=True)

    # 5. Explicitly labeled speculation
    sp_path = "data/raw/sft/speculative_labeled.jsonl"
    if not (os.path.exists(sp_path) and os.path.getsize(sp_path) > 0):
        print(f"[5/5] Labeled speculation ({len(SPECULATIVE_TOPICS)} topics)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            all_sp = []
            for _, rows in ex.map(job_speculation, SPECULATIVE_TOPICS):
                all_sp.extend(rows)
            added, tot = append_unique(sp_path, all_sp, qa_key)
            print(f"  -> added {added} labeled speculation pairs (total: {tot})", flush=True)
    else:
        print("[5/5] Labeled speculation already exists, skipping", flush=True)


if __name__ == "__main__":
    main()
