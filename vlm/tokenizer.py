"""Caption tokenizers: word-level (v1.0) and byte-level BPE 4k (v2.0)."""
import json
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


class WordTokenizer:
    pad, bos, eos, unk = 0, 1, 2, 3

    def __init__(self, vocab):
        assert vocab[:4] == SPECIALS
        self.itos = list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def split(text):
        return TOKEN_RE.findall(text.lower())

    @classmethod
    def train(cls, texts, max_vocab=8000, min_freq=2):
        counts = Counter()
        for t in texts:
            counts.update(cls.split(t))
        words = [w for w, n in counts.most_common(max_vocab - len(SPECIALS)) if n >= min_freq]
        return cls(SPECIALS + words)

    def encode(self, text):
        return [self.stoi.get(w, self.unk) for w in self.split(text)]

    def decode(self, ids):
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (self.pad, self.bos):
                continue
            words.append(self.itos[i])
        return re.sub(r" ([.,!?;:])", r"\1", " ".join(words))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


class BPETokenizer:
    """Byte-level BPE (v2.0), trained on the captions with Hugging Face `tokenizers`.

    No <unk>: any word, name or typo splits into known pieces. Same special ids and the same
    encode/decode/save/load interface as WordTokenizer, so the model code doesn't care which.
    """
    pad, bos, eos, unk = 0, 1, 2, 3

    def __init__(self, tk):
        self.tk = tk
        assert [tk.token_to_id(s) for s in SPECIALS] == [0, 1, 2, 3]

    def __len__(self):
        return self.tk.get_vocab_size()

    @classmethod
    def train(cls, texts, vocab_size=4096, min_freq=2):
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

        tk = Tokenizer(models.BPE())
        tk.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase(), normalizers.Strip()])
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq, special_tokens=SPECIALS,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        tk.train_from_iterator(texts, trainer=trainer)
        return cls(tk)

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i > self.unk:
                out.append(i)
        return self.tk.decode(out).strip()

    def save(self, path):
        self.tk.save(str(path))

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(str(path)))


def load_tokenizer(path):
    """tokenizer.json is a plain word list (v1.0 WordTokenizer) or a `tokenizers` file (v2.0 BPE)."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return WordTokenizer(data)
    return BPETokenizer.load(path)
