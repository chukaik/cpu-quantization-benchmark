import pytest
import torch

from qbench.evaluate import accuracy, predict


def test_accuracy_hand_made_example():
    # Positions 0, 1, 3 and 4 match; position 2 does not: 4 of 5 correct.
    assert accuracy([1, 0, 1, 1, 0], [1, 0, 0, 1, 0]) == pytest.approx(0.8)


def test_accuracy_all_right_and_all_wrong():
    assert accuracy([0, 1, 1], [0, 1, 1]) == 1.0
    assert accuracy([1, 0, 0], [0, 1, 1]) == 0.0


@pytest.mark.parametrize("preds, labels", [([1, 0], [1]), ([], [])])
def test_accuracy_rejects_bad_input(preds, labels):
    with pytest.raises(ValueError):
        accuracy(preds, labels)


class FixedLogits(torch.nn.Module):
    """Fake classifier: the logits for row i are the given row, so argmax is known."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits)
        self.batch_sizes = []

    def forward(self, input_ids, attention_mask):
        self.batch_sizes.append(input_ids.shape[0])
        out = self.logits[input_ids[:, 0]]
        return type("Output", (), {"logits": out})()


def test_predict_batches_and_keeps_order():
    model = FixedLogits([[0.0, 1.0], [2.0, 0.0], [0.0, 3.0], [1.0, 0.5], [0.1, 0.2]])
    enc = {"input_ids": torch.arange(5).unsqueeze(1), "attention_mask": torch.ones(5, 1)}
    assert predict(model, enc, batch_size=2) == [1, 0, 1, 0, 1]
    assert model.batch_sizes == [2, 2, 1]


def test_predict_matches_unbatched_on_tiny_model(tiny_distilbert, tiny_batch):
    with torch.inference_mode():
        expected = tiny_distilbert(**tiny_batch).logits.argmax(-1).tolist()
    assert predict(tiny_distilbert, tiny_batch, batch_size=3) == expected
