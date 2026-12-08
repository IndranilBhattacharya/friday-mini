"""Thin wrapper around the trained SentencePiece model + chat format helpers."""
import hashlib
import sentencepiece as spm

USER, ASSIST = "<|user|>", "<|assistant|>"


class Tok:
    def __init__(self, path: str = "data/tokenizer.model"):
        self.path = path
        self.sp = spm.SentencePieceProcessor(model_file=path)
        self.bos, self.eos = self.sp.bos_id(), self.sp.eos_id()
        self.user, self.assist = self.sp.piece_to_id(USER), self.sp.piece_to_id(ASSIST)
        self.vocab_size = self.sp.get_piece_size()
        with open(path, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()

    def encode(self, text: str):
        """text -> list of ids (no BOS/EOS added)"""
        return self.sp.encode(text)

    def decode(self, ids):
        """list of ids -> text"""
        return self.sp.decode([i for i in ids if i not in (self.bos, self.eos)])

    @staticmethod
    def prompt_text(question: str) -> str:
        """Plain text on purpose: special marker tokens got split into characters by Ollama. Plain words never do."""
        return f"Question: {question.strip()} Answer:"

    def prompt_ids(self, question: str):
        """Exactly what the model sees before it starts answering: <s> Question: ... Answer:"""
        return [self.bos] + self.encode(self.prompt_text(question))

    def _encode_turn(self, user_text: str, assistant_text: str):
        """Encode one (user, assistant) pair as one string so SentencePiece boundary matches inference."""
        p = self.encode(self.prompt_text(user_text))
        full = self.encode(self.prompt_text(user_text) + " " + assistant_text.strip())
        if full[:len(p)] != p:
            full = p + self.encode(" " + assistant_text.strip())
        return p, full[len(p):] + [self.eos]

    def chat_example(self, q: str, a: str):
        """
        One training example -> (ids, labels). Labels are -100 (= 'ignore') for the question part,
        so the model is only graded on the ANSWER.
        """
        p, ans_ids = self._encode_turn(q, a)
        return [self.bos] + p + ans_ids, [-100] * (1 + len(p)) + ans_ids

    def chat_multiturn(self, messages: list[dict]):
        """
        Multi-turn training example: [{'role': 'user'|'assistant', 'content': '...'}]
        User turns are masked with -100 so loss is only computed on assistant responses.
        """
        ids = [self.bos]
        labels = [-100]
        for i in range(0, len(messages), 2):
            u_text = messages[i]["content"].strip()
            a_text = messages[i + 1]["content"].strip() if i + 1 < len(messages) else ""
            p, ans_ids = self._encode_turn(u_text, a_text)
            ids += p + ans_ids
            labels += [-100] * len(p) + ans_ids
        return ids, labels

    def multiturn_prompt_ids(self, history: list[dict], question: str, max_ctx: int | None = None):
        """
        Serialize prior (user, assistant) turns + current user question using the EXACT token boundaries
        and EOS separators as chat_multiturn() and Ollama's Modelfile template.
        If max_ctx is given, drops oldest completed turn pairs so the newest context + current turn fit.
        """
        pairs = []
        for i in range(0, len(history) - 1, 2):
            if history[i].get("role") == "user" and history[i + 1].get("role") == "assistant":
                p, ans_ids = self._encode_turn(history[i]["content"], history[i + 1]["content"])
                pairs.append(p + ans_ids)
        curr = self.encode(self.prompt_text(question))
        while max_ctx is not None and pairs and (1 + sum(len(t) for t in pairs) + len(curr)) > max_ctx:
            pairs.pop(0)
        ids = [self.bos]
        for t in pairs:
            ids += t
        return ids + curr
