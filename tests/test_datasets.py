import re

from infer_lab.datasets import _long_context


class WordTokenizer:
    """Like a BPE tokenizer, joins a space to the word after it, so text cut and re-joined can shrink."""

    def __init__(self):
        self.vocab: list[str] = []

    def encode(self, text, add_special_tokens=True):
        pieces = re.findall(r" ?\S+|\s", text)
        self.vocab += [p for p in dict.fromkeys(pieces) if p not in self.vocab]
        return [self.vocab.index(p) for p in pieces]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


def test_long_context_prompts_have_the_length_the_server_will_count():
    tokenizer = WordTokenizer()
    prompts = _long_context(tokenizer, 3, 512, seed=0)
    assert [len(tokenizer.encode(p.text)) for p in prompts] == [512] * 3
    assert [p.prompt_tokens for p in prompts] == [512] * 3
    assert len({p.text[:20] for p in prompts}) == 3  # unique heads: no shared cached prefix
