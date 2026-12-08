"""
Generate casual real-world robustness SFT data using `agy` (Gemini 4 Hydrogen Medium):
  1. Merged/lowercase/hyphenless hero & actor spelling + direct power/list queries
     (e.g. "who plays ironman", "spiderman powers", "heroes of avengers", "list all the heroes")
  2. Casual "X vs Y" & "who is stronger/smarter" Marvel comparisons
  3. Multi-turn Comic-Origin -> MCU Actor & Best-Friend/Comparison pivot dialogues
  4. Degenerate/syntax/punctuation/gibberish prompt graceful clarifications ("clear()", "?", "...")

Excludes all frozen benchmark prompts in data/eval_benchmark.jsonl.
Outputs:
  - data/raw/sft/casual_chat_robustness.jsonl
  - data/raw/sft/casual_clarifications.jsonl
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import subprocess

MODEL = "Gemini 4 Hydrogen (Medium)"

MERGED_GROUPS = [
    "ironman (Tony Stark / Robert Downey Jr.): who plays ironman, who is the actor of ironman, ironman powers and suits, tell me about ironman",
    "spiderman (Peter Parker / Tom Holland, Tobey Maguire, Andrew Garfield): who plays spiderman, spiderman powers, spiderman actor in mcu, tell me about spiderman",
    "captainamerica / cap (Steve Rogers / Chris Evans / Sam Wilson Anthony Mackie): who plays captain america, captainamerica actor, powers of captain america, cap shield",
    "thor (Thor Odinson / Chris Hemsworth): who plays thor, powers of thor, what can thor do, thor hammer and axe, tell me about thor",
    "hulk (Bruce Banner / Mark Ruffalo / Edward Norton): who plays hulk, powers of hulk, how did bruce banner become hulk, smart hulk",
    "blackwidow (Natasha Romanoff / Scarlett Johansson): who plays blackwidow, blackwidow backstory, how did black widow die",
    "hawkeye (Clint Barton / Jeremy Renner): who plays hawkeye, hawkeye powers and skills, kate bishop",
    "doctorstrange / dr strange (Stephen Strange / Benedict Cumberbatch): who plays dr strange, doctor strange powers, time stone and kamar taj",
    "scarletwitch (Wanda Maximoff / Elizabeth Olsen): who plays scarletwitch, scarletwitch chaos magic powers, wandavision hex",
    "blackpanther (T'Challa Chadwick Boseman / Shuri Letitia Wright): who plays blackpanther, blackpanther suit and wakanda, vibranium powers",
    "antman & wasp (Scott Lang Paul Rudd / Hope Van Dyne Evangeline Lilly): who plays antman, antman powers pym particles quantum realm",
    "captainmarvel (Carol Danvers / Brie Larson): who plays captainmarvel, powers of captain marvel, how carol got powers",
    "starlord & guardians (Peter Quill Chris Pratt, Gamora Zoe Saldana, Groot Vin Diesel, Rocket Bradley Cooper): who plays starlord, guardians of the galaxy members, groot actor",
    "loki (Loki Laufeyson / Tom Hiddleston): who plays loki, loki powers illusions frost giant, loki TVA god of stories",
    "thanos & ultron (Thanos Josh Brolin, Ultron James Spader): who plays thanos, thanos powers infinity gauntlet, who created ultron in mcu vs comics",
    "xmen wolverine deadpool (Logan Hugh Jackman, Wade Wilson Ryan Reynolds, Magneto Ian McKellen / Michael Fassbender, Prof X Patrick Stewart / James McAvoy): who plays wolverine, who plays deadpool, xmen powers, dr doom rdj",
    "Avengers roster & Marvel heroes/villains lists: list all the heroes, list the avengers heroes, heroes of avengers, who are the original six avengers, list famous marvel villains, strongest avengers",
    "Creators vs Actors clarity: who created iron man vs who plays iron man, who created spider man vs who plays him, who directs the avengers movies (Joss Whedon, Russo Brothers)",
]

VS_COMPARISONS = [
    "ironman vs thor (also include 'who wins between iron man and thor' and 'is thor stronger than iron man')",
    "ironman vs captain america / who is stronger or more powerful: iron man or captain america",
    "thor vs hulk / who is stronger between thor and hulk in the mcu and comics",
    "scarlet witch vs doctor strange / chaos magic vs mystic arts who is stronger",
    "spiderman vs ironman / how do peter parker's powers compare to tony stark's armor",
    "spiderman vs venom / symbiotic abilities vs peter parker's spider-sense",
    "wolverine vs deadpool / healing factors, adamantium vs humor and fighting skill",
    "professor x vs magneto / telepathy and mutant coexistence vs magnetism and mutant supremacy",
    "thanos vs hulk / why thanos defeated hulk in infinity war hand-to-hand",
    "captain marvel vs thanos / binary cosmic strength vs infinity stones",
    "black panther vs captain america / vibranium suit, heart-shaped herb vs super-soldier serum shield",
    "loki vs doctor strange / asgardian illusion sorcery vs eldritch mystic arts",
]

MT_PIVOT_TOPICS = [
    "User asks casual comic/bio question ('who is ironman?'), Assistant answers with Stan Lee / Larry Lieber / Don Heck / Jack Kirby 1963 comic origin. Then User asks 'Who is the actor of Ironman?' -> Assistant clearly names Robert Downey Jr. in the MCU (explicitly NOT Don Heck/Jon Favreau!). Then User asks 'who plays his best friend?' -> Don Cheadle as Rhodey / War Machine (taking over from Terrence Howard).",
    "User asks 'who is captain america?', Assistant mentions Joe Simon and Jack Kirby 1941 comic creation. User follows up 'who portrays him in the movies?' -> Chris Evans (and Anthony Mackie later taking the shield as Sam Wilson). User follows up 'who is stronger, cap or ironman?' -> Balanced comparison of super-soldier serum/shield vs Stark's powered armor.",
    "User asks 'who is spiderman?', Assistant mentions Stan Lee and Steve Ditko 1962 Amazing Fantasy #15. User follows up 'who played him in the mcu?' -> Tom Holland (and Tobey Maguire / Andrew Garfield in previous live-action films). User follows up 'what are his powers?' -> wall-crawling, spider-sense, agility, web-shooters.",
    "User asks 'who is thor?', Assistant mentions Stan Lee, Larry Lieber, Jack Kirby and Asgard. User follows up 'who plays thor in mcu?' -> Chris Hemsworth. User follows up 'thor vs hulk who wins?' -> compares Thor's lightning/Mjolnir/Stormbreaker with Hulk's gamma rage strength.",
    "User asks 'tell me about black widow', Assistant answers Natasha Romanoff origin. User asks 'who is the actress?' -> Scarlett Johansson. User asks 'how did she die?' -> sacrificed herself on Vormir for the Soul Stone in Avengers: Endgame.",
    "User asks 'who is doctor doom', Assistant answers Victor von Doom ruler of Latveria and Stan Lee / Jack Kirby comics creation. User asks 'who plays him in avengers doomsday?' -> Robert Downey Jr. officially cast as Doctor Doom. User asks 'didn't he play iron man?' -> Yes, RDJ famously portrayed Tony Stark from 2008 to Endgame before returning as Doctor Doom.",
    "User asks 'explain wanda maximoff', Assistant answers Scarlet Witch / Chaos Magic / comics vs MCU. User asks 'who plays her?' -> Elizabeth Olsen. User asks 'her vs doctor strange?' -> compares her raw Chaos Magic reality-warping against Strange's disciplined Mystic Arts.",
    "User asks 'who is hulk', Assistant answers Bruce Banner and gamma radiation by Stan Lee & Jack Kirby. User asks 'who plays hulk in avengers?' -> Mark Ruffalo (following Eric Bana and Edward Norton). User asks 'is hulk smarter or stronger?' -> normally raw rage strength, though Smart Hulk merges Banner's genius intellect with Hulk's body.",
    "User asks 'who is loki', Assistant answers Frost Giant / Odin's adopted son / God of Mischief. User asks 'who acts as loki?' -> Tom Hiddleston. User asks 'is hela his sister or daughter?' -> In MCU she is Odin's firstborn (his adoptive sister), whereas in Marvel Comics Hela is Loki's biological daughter.",
    "User asks 'who is deadpool', Assistant answers Wade Wilson created by Rob Liefeld and Fabian Nicieza. User asks 'who portrays deadpool?' -> Ryan Reynolds. User asks 'deadpool vs wolverine powers' -> compares Deadpool's extreme healing + fourth-wall breaking with Wolverine's healing + indestructible adamantium claws.",
]


def norm_key(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def load_bench_norms() -> set[str]:
    if not os.path.exists("data/eval_benchmark.jsonl"):
        return set()
    return {norm_key(json.loads(l)["prompt"]) for l in open("data/eval_benchmark.jsonl", encoding="utf-8")}


def call_agy(prompt: str, timeout: int = 95) -> str:
    single_line = re.sub(r"\s+", " ", prompt).strip().replace('"', "'")
    r = subprocess.run(
        ["agy", "--print", single_line, "--model", MODEL, "--output-format", "text"],
        capture_output=True, text=True, timeout=timeout, shell=True, encoding="utf-8", errors="replace",
    )
    return (r.stdout or "").strip()


def parse_jsonl(txt: str) -> list[dict]:
    out = []
    dec = json.JSONDecoder()
    i, n = 0, len(txt)
    while i < n:
        idx = txt.find("{", i)
        if idx < 0:
            break
        try:
            obj, end = dec.raw_decode(txt, idx)
            if isinstance(obj, dict):
                out.append(obj)
            i = end
        except json.JSONDecodeError:
            i = idx + 1
    return out


def gen_merged(topic: str) -> list[dict]:
    prompt = (
        f"You are generating training Q&A pairs for a Marvel AI assistant so it handles casual spelling, lowercase, merged names (like 'ironman', 'spiderman', 'xmen', 'antman', 'scarletwitch', 'dr strange'), and simple short queries cleanly.\n"
        f"Topic & target variants:\n{topic}\n\n"
        "Output ONLY JSON lines (one per line, no markdown):\n"
        '{"q": "...", "a": "..."}\n'
        "Generate 18 diverse Q&A pairs matching how real users type casually in a terminal (lowercase, missing spaces, typos like 'ironman', 'captain america actor', 'list all the heroes', 'powers of thor'). Keep answers 100% factually accurate, crisp (2-3 sentences), clearly naming the actor/creator/powers without inventing nonsense."
    )
    return parse_jsonl(call_agy(prompt))


def gen_vs(topic: str) -> list[dict]:
    prompt = (
        f"Generate 14 training Q&A pairs for casual Marvel 'vs' and comparison questions:\n{topic}\n\n"
        "Include lowercase casual forms like 'ironman vs thor', 'who wins iron man or cap', 'who is more powerful between X and Y', plus full-sentence forms.\n"
        "Answers must directly compare BOTH characters' powers, strengths, fighting styles, or canonical outcomes (2-3 accurate sentences). NEVER dodge with unrelated character bios.\n"
        'Output ONLY JSON lines: {"q": "...", "a": "..."}'
    )
    return parse_jsonl(call_agy(prompt))


def gen_mt_pivot(scenario: str) -> list[dict]:
    prompt = (
        f"Generate 6 distinct multi-turn conversations (2-3 user+assistant turns each) covering variations of this natural follow-up scenario:\n{scenario}\n\n"
        "Vary casual casing/phrasing ('who is ironman?', 'who plays him?', 'who is the actor of ironman?', 'who portrays the role?'). Make sure Turn 2/3 ALWAYS pays attention to the user's NEW question (actor vs creator vs best friend vs comparison) and stays 100% accurate.\n"
        'Output ONLY raw JSON lines (one JSON object per line, keys "messages" -> [{"role":"user","content":"..."},{"role":"assistant","content":"..."},...]):'
    )
    return parse_jsonl(call_agy(prompt))


def build_clarifications() -> list[dict]:
    prompts = [
        "?", "??", "???", "!", "...", ".", "..", "-", "/", "/?", "clear()", "reset()", "cls", "exit()", "quit()",
        "help()", "print()", "ls", "cd", "pwd", "dir", "\"\"\"", "\"\"", "''", "asdf", "qwerty", "zxcv", "123",
        "...", "hmmm", "hmm", "ummm", "ok", "okay", "k", "kk", "wait", "wut", "huh?", "wat", "idk", "test",
        "testing", "test 123", "yo?", "hello?", "hi?", "sup", "lol", "lmao", "bruh", "nope", "yes", "yeah", "no",
        "continue", "more", "next", "what", "why", "how", "who", "when", "where", "explain", "tell me", "say something",
        "anything", "nothing", "check", "ping", "abc", "xyz", ";", "()", "{}", "[]",
    ]
    ans_opts = [
        "It looks like that wasn't a complete Marvel question! Ask me about any Marvel superhero, villain, MCU movie, comic storyline, or actor.",
        "Could you clarify what Marvel character, comic, movie, or actor you'd like to ask about?",
        "I didn't catch a specific Marvel topic there, boss. Try asking something like 'Who plays Iron Man?' or 'Compare Thor and Hulk.'",
    ]
    rows = []
    for i, q in enumerate(prompts):
        rows.append({"q": q, "a": ans_opts[i % len(ans_opts)], "source": "casual_clarify"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mt_only", action="store_true")
    a = ap.parse_args()
    os.makedirs("data/raw/sft", exist_ok=True)
    bench_norms = load_bench_norms()

    out_path = "data/raw/sft/casual_chat_robustness.jsonl"
    clar_path = "data/raw/sft/casual_clarifications.jsonl"

    jobs = []
    if not a.mt_only:
        for t in MERGED_GROUPS:
            jobs.append(("merged", t))
        for t in VS_COMPARISONS:
            jobs.append(("vs", t))
    for t in MT_PIVOT_TOPICS:
        jobs.append(("mt", t))

    print(f"Running {len(jobs)} Gemini casual-robustness generation jobs with {a.workers} workers...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        for kind, topic in jobs:
            fn = gen_merged if kind == "merged" else (gen_vs if kind == "vs" else gen_mt_pivot)
            futs[ex.submit(fn, topic)] = (kind, topic)
        done = 0
        for f in as_completed(futs):
            done += 1
            kind, topic = futs[f]
            try:
                rows = f.result()
            except Exception as e:
                print(f"  WARN ({kind}): {e}", flush=True)
                rows = []
            for r in rows:
                if "q" in r and "a" in r:
                    qk = norm_key(str(r["q"]))
                    if qk in bench_norms or len(str(r["q"]).strip()) < 2 or len(str(r["a"]).strip()) < 10:
                        continue
                    results.append({"q": str(r["q"]).strip(), "a": str(r["a"]).strip(), "source": f"casual_{kind}"})
                elif "messages" in r and isinstance(r["messages"], list) and len(r["messages"]) >= 4:
                    msgs = r["messages"]
                    if all(isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip() for m in msgs):
                        roles = [m["role"] for m in msgs]
                        if roles == ["user", "assistant"] * (len(msgs) // 2):
                            results.append({"messages": [{"role": m["role"], "content": str(m["content"]).strip()} for m in msgs], "source": "casual_mt_pivot"})
            if done % 5 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} jobs -> {len(results)} rows", flush=True)

    mode = "a" if a.mt_only else "w"
    with open(out_path, mode, encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    clar_rows = [r for r in build_clarifications() if norm_key(r["q"]) not in bench_norms]
    with open(clar_path, "w", encoding="utf-8") as f:
        for r in clar_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"DONE: wrote {len(results)} rows -> {out_path} and {len(clar_rows)} rows -> {clar_path}", flush=True)


if __name__ == "__main__":
    main()
