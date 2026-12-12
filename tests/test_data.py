from qbench.data import MAX_LENGTH, tokenize


class FakeTokenizer:
    """Records the arguments it is called with, so no real tokenizer is downloaded."""

    def __call__(self, sentences, **kwargs):
        self.kwargs = kwargs
        return {"n": len(sentences)}


def test_tokenize_pads_and_truncates_to_128():
    tok = FakeTokenizer()
    tokenize(tok, ["a", "b"])
    assert tok.kwargs == {
        "padding": "max_length",
        "truncation": True,
        "max_length": MAX_LENGTH,
        "return_tensors": "pt",
    }
    assert MAX_LENGTH == 128
