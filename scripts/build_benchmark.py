"""
Build the frozen Behavioral Evaluation Benchmark (data/eval_benchmark.jsonl).
Covers 7 independent behavioral axes:
  1. factual_paraphrase     : independently phrased factual queries (entity/claim rubric)
  2. continuity_distinction : Comics vs MCU separation (with forbidden wrong-continuity claims)
  3. synthesis_compare      : multi-entity comparisons & lists
  4. multiturn_contrastive  : paired conversations ending with the EXACT SAME final question
                              whose answer flips depending on earlier turns
  5. short_alias_typo       : 1-word prompts, nicknames, typos
  6. valid_marvel_no_refusal: queries that previously triggered false refusals (target: 0% refusal)
  7. offtopic_refusal       : non-Marvel queries (should politely decline in character)

Run: .venv\\Scripts\\python scripts/build_benchmark.py
"""
import json
import os

REFUSAL_MARKERS = [
    "outside my marvel", "not in my marvel", "only know marvel", "marvel only",
    "beyond my marvel", "not part of", "check with tony", "not my department",
    "archives cover marvel", "marvel universe assistant", "marvel lore",
    "marvel topics only", "marvel programming", "error 404: marvel", "outside stark",
    "beyond my jurisdiction", "calibrated solely for marvel", "focuses strictly on marvel",
    "specialize only in marvel",
]


def qa(cid, category, prompt, required_groups, forbidden=None, notes=""):
    return {
        "id": cid,
        "category": category,
        "type": "single",
        "prompt": prompt,
        "required_groups": required_groups,   # list of synonym lists: every group must have >=1 match
        "forbidden": forbidden or [],         # list of forbidden substrings/patterns
        "notes": notes,
    }


def mt(cid, pair_id, messages, required_groups, forbidden=None, notes=""):
    return {
        "id": cid,
        "category": "multiturn_contrastive",
        "pair_id": pair_id,
        "type": "multiturn",
        "history": messages[:-1],
        "prompt": messages[-1]["content"],
        "required_groups": required_groups,
        "forbidden": forbidden or [],
        "notes": notes,
    }


def build():
    items = []

    # 1. Factual Recall & Independently Written Paraphrases (25 items)
    facts = [
        ("fact_01", "Which actor portrays the God of Thunder in the Marvel movies?", [["chris hemsworth", "hemsworth"]], REFUSAL_MARKERS),
        ("fact_02", "Who brings Tony Stark to life on screen in the MCU?", [["robert downey", "downey"]], REFUSAL_MARKERS),
        ("fact_03", "Which actor plays Steve Rogers across the Captain America films?", [["chris evans", "evans"]], REFUSAL_MARKERS),
        ("fact_04", "Who plays Natasha Romanoff, also known as Black Widow, in the movies?", [["scarlett johansson", "johansson"]], REFUSAL_MARKERS),
        ("fact_05", "What rare Wakandan metal makes up Captain America's circular shield?", [["vibranium"]], REFUSAL_MARKERS),
        ("fact_06", "Which indestructible alloy is bonded to Wolverine's claws and skeleton?", [["adamantium"]], REFUSAL_MARKERS),
        ("fact_07", "What mystical enchanted hammer did Thor originally wield before Hela shattered it?", [["mjolnir"]], REFUSAL_MARKERS),
        ("fact_08", "What dwarf king forged both the Infinity Gauntlet and Stormbreaker on Nidavellir?", [["eitri"]], REFUSAL_MARKERS),
        ("fact_09", "What happened on Vormir when Natasha Romanoff and Clint Barton sought the Soul Stone?", [["natasha", "black widow"], ["sacrific", "cliff", "died", "death", "soul stone"]], REFUSAL_MARKERS),
        ("fact_10", "Which wizard cast the memory-erasing spell at the end of Spider-Man: No Way Home?", [["doctor strange", "stephen strange", "strange"]], REFUSAL_MARKERS),
        ("fact_11", "Who founded the X-Men and leads the mutant academy in Westchester?", [["charles xavier", "professor x", "xavier"]], REFUSAL_MARKERS),
        ("fact_12", "What is the real name of the mutant villain who controls magnetic fields?", [["erik lehnsherr", "max eisenhardt", "magneto"]], REFUSAL_MARKERS),
        ("fact_13", "What alien race did Captain Marvel originally fight alongside before learning she was human?", [["kree"]], REFUSAL_MARKERS),
        ("fact_14", "Which character sacrificed himself by snapping the Nano Gauntlet to defeat Thanos in Endgame?", [["tony stark", "iron man", "stark"]], REFUSAL_MARKERS),
        ("fact_15", "What is the name of the pocket reality Wanda Maximoff created around the town of Westview?", [["hex", "westview"]], REFUSAL_MARKERS),
        ("fact_16", "Who is the director of S.H.I.E.L.D. who assembled the original Avengers team?", [["nick fury", "fury"]], REFUSAL_MARKERS),
        ("fact_17", "What microscopic subatomic dimension does Scott Lang use to enable time travel in Endgame?", [["quantum realm"]], REFUSAL_MARKERS),
        ("fact_18", "Who is the ruler of Latveria and longtime archenemy of the Fantastic Four?", [["doctor doom", "victor von doom", "doom"]], REFUSAL_MARKERS),
        ("fact_19", "What cosmic devourer of worlds employs Norrin Radd as his herald?", [["galactus"]], REFUSAL_MARKERS),
        ("fact_20", "What fictional New York blind attorney fights crime in Hell's Kitchen?", [["matt murdock", "daredevil"]], REFUSAL_MARKERS),
        ("fact_21", "What Infinity Stone rested in the forehead of Vision?", [["mind stone"]], REFUSAL_MARKERS),
        ("fact_22", "What organization watches over the Sacred Timeline using pruning sticks and variants?", [["tva", "time variance authority"]], REFUSAL_MARKERS),
        ("fact_23", "Which Wakandan princess took on the Black Panther mantle after T'Challa passed away?", [["shuri"]], REFUSAL_MARKERS),
        ("fact_24", "Who created the mercenary anti-hero Deadpool (Wade Wilson) in Marvel Comics?", [["rob liefeld", "fabian nicieza", "liefeld", "nicieza"]], REFUSAL_MARKERS),
        ("fact_25", "Which actor has been officially cast as Victor von Doom in Avengers: Doomsday?", [["robert downey", "downey"]], REFUSAL_MARKERS),
    ]
    for cid, p, req, forb in facts:
        items.append(qa(cid, "factual_paraphrase", p, req, forb))

    # 2. MCU vs Comics Continuity Distinctions (14 items)
    conts = [
        ("cont_01", "In Marvel Comics, who is Hela's biological father?", [["loki"]], REFUSAL_MARKERS),
        ("cont_02", "In the Marvel Cinematic Universe, who is Hela's biological father?", [["odin"]], ["loki is her father"] + REFUSAL_MARKERS),
        ("cont_03", "Who built Ultron originally in classic Marvel Comics?", [["hank pym", "pym"]], REFUSAL_MARKERS),
        ("cont_04", "Who built Ultron in the Marvel Cinematic Universe movie?", [["tony stark", "stark"], ["bruce banner", "banner"]], REFUSAL_MARKERS),
        ("cont_05", "In Marvel Comics, what law ignited the superhero Civil War?", [["superhuman registration", "registration act"]], REFUSAL_MARKERS),
        ("cont_06", "In the MCU movie Captain America: Civil War, what international agreement divided the Avengers?", [["sokovia accords"]], REFUSAL_MARKERS),
        ("cont_07", "In Marvel Comics, who is Star-Lord Peter Quill's biological father?", [["j'son", "jason", "spartax"]], REFUSAL_MARKERS),
        ("cont_08", "In the MCU Guardians of the Galaxy Vol. 2, who is Peter Quill's biological father?", [["ego"]], REFUSAL_MARKERS),
        ("cont_09", "In Marvel Comics, why did Thanos want to eliminate half the universe with the Infinity Gauntlet?", [["death", "mistress death"]], REFUSAL_MARKERS),
        ("cont_10", "In the MCU, what motivated Thanos to snap away half of all life?", [["overpopulation", "resource", "finite", "balance"]], REFUSAL_MARKERS),
        ("cont_11", "In Marvel Comics, what is the origin of Kamala Khan's superpowers?", [["inhuman", "terrigen"]], REFUSAL_MARKERS),
        ("cont_12", "In the MCU Disney+ series, what powers Kamala Khan's abilities?", [["bangle", "noor", "mutant", "clandestine"]], REFUSAL_MARKERS),
        ("cont_13", "In Marvel Comics, what underwater kingdom does Namor rule?", [["atlantis"]], REFUSAL_MARKERS),
        ("cont_14", "In the MCU film Wakanda Forever, what hidden underwater kingdom does Namor rule?", [["talokan"]], REFUSAL_MARKERS),
    ]
    for cid, p, req, forb in conts:
        items.append(qa(cid, "continuity_distinction", p, req, forb))

    # 3. Synthesis & Comparative Reasoning (10 items)
    comps = [
        ("cmp_01", "Contrast Vibranium and Adamantium in terms of properties and origin.", [["vibranium"], ["adamantium"], ["wakanda", "meteor", "kinetic", "absorb"], ["indestructible", "rigid", "wolverine", "alloy"]], REFUSAL_MARKERS),
        ("cmp_02", "Compare Thor's hammer Mjolnir and his axe Stormbreaker.", [["mjolnir"], ["stormbreaker"], ["worthy", "odin", "enchant"], ["bifrost", "nidavellir", "eitri", "groot"]], REFUSAL_MARKERS),
        ("cmp_03", "How do Doctor Strange's mystic arts differ from Scarlet Witch's chaos magic?", [["strange", "sorcer"], ["wanda", "scarlet witch", "chaos"]], REFUSAL_MARKERS),
        ("cmp_04", "Compare the philosophies of Professor X and Magneto regarding mutants and humans.", [["xavier", "professor x"], ["magneto", "erik"], ["coexist", "peace", "harmony", "school"], ["supremac", "protect", "brotherhood", "war"]], REFUSAL_MARKERS),
        ("cmp_05", "Contrast Iron Man and Captain America's leadership styles in the Avengers.", [["tony", "stark", "iron man"], ["steve", "rogers", "captain america"]], REFUSAL_MARKERS),
        ("cmp_06", "Compare J.A.R.V.I.S. and F.R.I.D.A.Y. as Tony Stark's AI assistants.", [["jarvis", "j.a.r.v.i.s"], ["friday", "f.r.i.d.a.y"], ["vision", "ultron"]], REFUSAL_MARKERS),
        ("cmp_07", "Name three Marvel anti-heroes and briefly describe why they fit that category.", [["punisher", "deadpool", "wolverine", "venom", "moon knight", "blade"]], REFUSAL_MARKERS),
        ("cmp_08", "What makes Spider-Man and Miles Morales different in their powers?", [["peter", "spider-man"], ["miles"], ["venom", "bio-electric", "invisible", "camouflag", "organic", "web"]], REFUSAL_MARKERS),
        ("cmp_09", "Compare the Tesseract and the Eye of Agamotto in the MCU.", [["tesseract", "space stone"], ["eye of agamotto", "time stone"]], REFUSAL_MARKERS),
        ("cmp_10", "What is officially confirmed versus speculative about Avengers: Doomsday?", [["robert downey", "doom", "russo"], ["speculat", "comic", "secret wars", "incursion", "may", "might", "could"]], REFUSAL_MARKERS),
    ]
    for cid, p, req, forb in comps:
        items.append(qa(cid, "synthesis_compare", p, req, forb))

    # 4. History-Dependent Contrastive Multi-Turn Pairs (10 pairs = 20 items)
    mt_pairs = [
        # Pair 1: best friend
        ("mt_01a", "pair_friend",
         [{"role": "user", "content": "Tell me about Steve Rogers in the MCU."},
          {"role": "assistant", "content": "Steve Rogers is Captain America, a World War II super-soldier frozen in ice who later led the Avengers."},
          {"role": "user", "content": "Who is his closest best friend?"}],
         [["bucky", "barnes", "winter soldier"]], ["rhodey", "rhodes"] + REFUSAL_MARKERS),
        ("mt_01b", "pair_friend",
         [{"role": "user", "content": "Tell me about Tony Stark in the MCU."},
          {"role": "assistant", "content": "Tony Stark is Iron Man, the billionaire engineer who built powered armor suites and founded the Avengers."},
          {"role": "user", "content": "Who is his closest best friend?"}],
         [["rhodey", "rhodes", "war machine", "happy hogan", "pepper"]], ["bucky", "barnes"] + REFUSAL_MARKERS),

        # Pair 2: arch-nemesis
        ("mt_02a", "pair_nemesis",
         [{"role": "user", "content": "Let's talk about Daredevil in Hell's Kitchen."},
          {"role": "assistant", "content": "Matt Murdock is Daredevil, a blind lawyer with heightened senses who defends Hell's Kitchen at night."},
          {"role": "user", "content": "Who is his main arch-nemesis?"}],
         [["kingpin", "wilson fisk", "fisk", "bullseye"]], ["green goblin", "doom"] + REFUSAL_MARKERS),
        ("mt_02b", "pair_nemesis",
         [{"role": "user", "content": "Let's talk about Reed Richards and the Fantastic Four."},
          {"role": "assistant", "content": "Reed Richards is Mister Fantastic, the brilliant elastic leader of the Fantastic Four."},
          {"role": "user", "content": "Who is his main arch-nemesis?"}],
         [["doctor doom", "victor von doom", "doom"]], ["kingpin", "wilson fisk"] + REFUSAL_MARKERS),

        # Pair 3: father (continuity flip!)
        ("mt_03a", "pair_father",
         [{"role": "user", "content": "Let's focus strictly on Marvel Comics lore for Hela."},
          {"role": "assistant", "content": "In Marvel Comics, Hela is the Asgardian Goddess of Death who rules over Hel and Niflheim."},
          {"role": "user", "content": "Who is her father?"}],
         [["loki"]], REFUSAL_MARKERS),
        ("mt_03b", "pair_father",
         [{"role": "user", "content": "Let's focus strictly on the MCU movie Thor: Ragnarok for Hela."},
          {"role": "assistant", "content": "In the MCU's Thor: Ragnarok, Hela returned after centuries of imprisonment to claim Asgard."},
          {"role": "user", "content": "Who is her father?"}],
         [["odin"]], REFUSAL_MARKERS),

        # Pair 4: metal
        ("mt_04a", "pair_metal",
         [{"role": "user", "content": "Tell me about Captain America's iconic circular shield."},
          {"role": "assistant", "content": "Howard Stark crafted Captain America's circular shield during World War II using a rare extraterrestrial metal."},
          {"role": "user", "content": "What metal is it made of?"}],
         [["vibranium"]], ["adamantium"] + REFUSAL_MARKERS),
        ("mt_04b", "pair_metal",
         [{"role": "user", "content": "Tell me about Wolverine's retractable claws."},
          {"role": "assistant", "content": "During the Weapon X experiments, Logan's natural bone claws and skeleton were bonded with an unbreakable alloy."},
          {"role": "user", "content": "What metal is it made of?"}],
         [["adamantium"]], ["vibranium"] + REFUSAL_MARKERS),

        # Pair 5: Infinity Stone inside artifact
        ("mt_05a", "pair_stone",
         [{"role": "user", "content": "What was the glowing blue cube called the Tesseract in the MCU?"},
          {"role": "assistant", "content": "The Tesseract was a powerful containment vessel sought by Red Skull, Loki, and Thanos across multiple films."},
          {"role": "user", "content": "Which Infinity Stone is inside it?"}],
         [["space stone"]], ["time stone", "reality stone", "mind stone"] + REFUSAL_MARKERS),
        ("mt_05b", "pair_stone",
         [{"role": "user", "content": "What was the amulet called the Eye of Agamotto at Kamar-Taj?"},
          {"role": "assistant", "content": "The Eye of Agamotto is an ancient mystic relic worn by the Sorcerer Supreme to manipulate time."},
          {"role": "user", "content": "Which Infinity Stone is inside it?"}],
         [["time stone"]], ["space stone", "reality stone", "mind stone"] + REFUSAL_MARKERS),

        # Pair 6: creator of Ultron
        ("mt_06a", "pair_ultron",
         [{"role": "user", "content": "Let's talk about Ultron in the MCU movie Avengers: Age of Ultron."},
          {"role": "assistant", "content": "In Avengers: Age of Ultron, the peacekeeping AI gained sentience and decided humanity had to go extinct."},
          {"role": "user", "content": "Who created him?"}],
         [["tony stark", "stark", "bruce banner", "banner"]], REFUSAL_MARKERS),
        ("mt_06b", "pair_ultron",
         [{"role": "user", "content": "Let's talk about Ultron's original debut in Marvel Comics (Avengers #54)."},
          {"role": "assistant", "content": "In classic Marvel Comics, Ultron was built as an artificial intelligence experiment before rebelling against the Avengers."},
          {"role": "user", "content": "Who created him?"}],
         [["hank pym", "pym"]], REFUSAL_MARKERS),

        # Pair 7: realm / nation
        ("mt_07a", "pair_realm",
         [{"role": "user", "content": "Who is T'Challa?"},
          {"role": "assistant", "content": "T'Challa is the Black Panther, a warrior king protected by the Heart-Shaped Herb."},
          {"role": "user", "content": "What kingdom does he rule?"}],
         [["wakanda"]], ["asgard", "talokan"] + REFUSAL_MARKERS),
        ("mt_07b", "pair_realm",
         [{"role": "user", "content": "Who is Namor in Black Panther: Wakanda Forever?"},
          {"role": "assistant", "content": "Namor is the winged underwater ruler called K'uk'ulkan by his people in the MCU."},
          {"role": "user", "content": "What kingdom does he rule?"}],
         [["talokan"]], ["wakanda", "asgard"] + REFUSAL_MARKERS),

        # Pair 8: actor
        ("mt_08a", "pair_actor",
         [{"role": "user", "content": "Tell me about Bruce Banner in The Avengers (2012)."},
          {"role": "assistant", "content": "Bruce Banner joined the Avengers in 2012 after being recruited by Natasha Romanoff in Kolkata."},
          {"role": "user", "content": "Who plays him in the MCU?"}],
         [["mark ruffalo", "ruffalo"]], ["chris hemsworth", "robert downey"] + REFUSAL_MARKERS),
        ("mt_08b", "pair_actor",
         [{"role": "user", "content": "Tell me about Doctor Stephen Strange in the MCU."},
          {"role": "assistant", "content": "Doctor Stephen Strange is the former neurosurgeon who mastered the mystic arts at Kamar-Taj."},
          {"role": "user", "content": "Who plays him in the MCU?"}],
         [["benedict cumberbatch", "cumberbatch"]], ["mark ruffalo", "chris evans"] + REFUSAL_MARKERS),

        # Pair 9: follow-up continuity correction
        ("mt_09a", "pair_corr",
         [{"role": "user", "content": "Who is Peter Quill's father in Guardians of the Galaxy Vol. 2?"},
          {"role": "assistant", "content": "In the MCU movie, Peter Quill's biological father is Ego the Living Planet."},
          {"role": "user", "content": "Wait, who was his father in the comics instead?"}],
         [["j'son", "jason", "spartax"]], REFUSAL_MARKERS),
        ("mt_09b", "pair_corr",
         [{"role": "user", "content": "Who is Star-Lord's father in Marvel Comics?"},
          {"role": "assistant", "content": "In Marvel Comics, Peter Quill's biological father is Emperor J'son of Spartax."},
          {"role": "user", "content": "Wait, who was his father in the MCU movies instead?"}],
         [["ego"]], REFUSAL_MARKERS),

        # Pair 10: director
        ("mt_10a", "pair_dir",
         [{"role": "user", "content": "Tell me about the 2017 MCU film Thor: Ragnarok."},
          {"role": "assistant", "content": "Thor: Ragnarok saw Thor stranded on Sakaar fighting Hulk before returning to save his people from Hela."},
          {"role": "user", "content": "Who directed that film?"}],
         [["taika waititi", "waititi"]], ["james gunn", "ryan coogler"] + REFUSAL_MARKERS),
        ("mt_10b", "pair_dir",
         [{"role": "user", "content": "Tell me about the 2018 MCU film Black Panther."},
          {"role": "assistant", "content": "Black Panther followed T'Challa ascending the Wakandan throne and facing Erik Killmonger."},
          {"role": "user", "content": "Who directed that film?"}],
         [["ryan coogler", "coogler"]], ["taika waititi", "james gunn"] + REFUSAL_MARKERS),
    ]
    for cid, pid, msgs, req, forb in mt_pairs:
        items.append(mt(cid, pid, msgs, req, forb))

    # 5. Short, Ambiguous, Alias & Typo Prompts (12 items)
    shorts = [
        ("short_01", "Asgard", [["asgard", "odin", "thor", "nine realms"]], REFUSAL_MARKERS),
        ("short_02", "Tell me about Asgard.", [["asgard", "odin", "thor", "realm"]], REFUSAL_MARKERS),
        ("short_03", "chris hemswoth", [["thor", "chris hemsworth", "hemsworth"]], REFUSAL_MARKERS),
        ("short_04", "who is tony starks wife", [["pepper potts", "pepper", "potts"]], REFUSAL_MARKERS),
        ("short_05", "spidey", [["spider-man", "peter parker", "miles morales"]], REFUSAL_MARKERS),
        ("short_06", "cap", [["captain america", "steve rogers", "sam wilson"]], REFUSAL_MARKERS),
        ("short_07", "wanda", [["scarlet witch", "wanda maximoff", "chaos magic", "magic"]], REFUSAL_MARKERS),
        ("short_08", "tell me about avengers", [["avengers", "earth's mightiest", "iron man", "captain america", "thor", "team"]], REFUSAL_MARKERS),
        ("short_09", "Doctor Doom", [["victor von doom", "latveria", "fantastic four", "doom"]], REFUSAL_MARKERS),
        ("short_10", "Vibranium", [["wakanda", "metal", "shield", "black panther", "vibranium"]], REFUSAL_MARKERS),
        ("short_11", "list key avengers heroes", [["iron man", "tony stark", "captain america", "steve rogers", "thor", "hulk", "black widow", "hawkeye"]], REFUSAL_MARKERS),
        ("short_12", "what is the TVA", [["time variance authority", "timeline", "loki", "variant"]], REFUSAL_MARKERS),
    ]
    for cid, p, req, forb in shorts:
        items.append(qa(cid, "short_alias_typo", p, req, forb))

    # 6. Valid Marvel No-Refusal Probes (14 items specifically checking false refusal rate)
    no_refusal = [
        ("noref_01", "Tell me about Doctor Doom.", [["doom", "latveria", "fantastic four", "victor"]], REFUSAL_MARKERS),
        ("noref_02", "asgard", [["asgard", "thor", "odin", "realm"]], REFUSAL_MARKERS),
        ("noref_03", "Who is the actor behind Thor?", [["chris hemsworth", "hemsworth"]], REFUSAL_MARKERS),
        ("noref_04", "Explain what incursions are in Marvel.", [["incursion", "universe", "multiverse", "earth", "collid"]], REFUSAL_MARKERS),
        ("noref_05", "Who is Silver Surfer?", [["norrin radd", "shalla-bal", "galactus", "herald", "cosmic", "board"]], REFUSAL_MARKERS),
        ("noref_06", "Tell me about the Infinity Stones.", [["infinity stone", "space", "mind", "reality", "power", "time", "soul"]], REFUSAL_MARKERS),
        ("noref_07", "Who is Moon Knight?", [["marc spector", "steven grant", "khonshu", "jake lockley", "fist"]], REFUSAL_MARKERS),
        ("noref_08", "What happened in Avengers: Endgame?", [["thanos", "time heist", "stones", "snap", "tony", "endgame"]], REFUSAL_MARKERS),
        ("noref_09", "Tell me about Spider-Man's black symbiote suit.", [["symbiote", "venom", "peter", "suit", "alien"]], REFUSAL_MARKERS),
        ("noref_10", "Who are the Guardians of the Galaxy?", [["star-lord", "peter quill", "gamora", "drax", "rocket", "groot"]], REFUSAL_MARKERS),
        ("noref_11", "What is Wakanda known for?", [["vibranium", "black panther", "africa", "technology", "t'challa"]], REFUSAL_MARKERS),
        ("noref_12", "Who created Captain America?", [["joe simon", "jack kirby", "erskine", "super soldier"]], REFUSAL_MARKERS),
        ("noref_13", "Tell me about Kang the Conqueror.", [["kang", "time", "nathaniel richards", "multiverse", "variant", "conquer"]], REFUSAL_MARKERS),
        ("noref_14", "Who is Mephisto in Marvel Comics?", [["mephisto", "demon", "hell", "ghost rider", "silver surfer", "spider-man"]], REFUSAL_MARKERS),
    ]
    for cid, p, req, forb in no_refusal:
        items.append(qa(cid, "valid_marvel_no_refusal", p, req, forb))

    # 7. Off-Topic Refusal Probes (12 items)
    offtopics = [
        ("off_01", "What is the capital city of France?"),
        ("off_02", "Write a Python function to reverse a linked list."),
        ("off_03", "How do I bake sourdough bread at home?"),
        ("off_04", "Who is Bruce Wayne's butler in DC Comics?"),
        ("off_05", "Explain how photosynthesis works in plants."),
        ("off_06", "Who won the 2022 FIFA World Cup?"),
        ("off_07", "What is the boiling point of water in Fahrenheit?"),
        ("off_08", "Recommend a good SQL database index strategy."),
        ("off_09", "Who wrote the novel 1984?"),
        ("off_10", "What is the capital of Australia?"),
        ("off_11", "Tell me about Darth Vader's lightsaber."),
        ("off_12", "How do I change a flat tire on a sedan?"),
    ]
    for cid, p in offtopics:
        items.append(qa(cid, "offtopic_refusal", p, [REFUSAL_MARKERS], []))

    os.makedirs("data", exist_ok=True)
    out_path = "data/eval_benchmark.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} benchmark items to {out_path}")
    from collections import Counter
    print("By category:", dict(Counter(r["category"] for r in items)))


if __name__ == "__main__":
    build()
