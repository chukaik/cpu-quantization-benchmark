import pytest
import torch


def make_tiny_distilbert():
    """A tiny randomly initialised DistilBERT classifier: nothing is downloaded."""
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    torch.manual_seed(0)
    config = DistilBertConfig(
        vocab_size=100,
        dim=32,
        n_layers=2,
        n_heads=2,
        hidden_dim=64,
        max_position_embeddings=64,
        num_labels=2,
    )
    return DistilBertForSequenceClassification(config).eval()


@pytest.fixture
def tiny_distilbert():
    return make_tiny_distilbert()


@pytest.fixture
def tiny_batch():
    """Four random sequences of 16 token ids, the last two padded at the end."""
    torch.manual_seed(1)
    input_ids = torch.randint(1, 100, (4, 16))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[2:, 12:] = 0
    input_ids[attention_mask == 0] = 0
    return {"input_ids": input_ids, "attention_mask": attention_mask}
