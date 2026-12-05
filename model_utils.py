"""Shared tokenizer loader, preprocessing, and PyTorch LSTM model utilities."""

from pathlib import Path
import pickle
import re
import string
import torch
import torch.nn as nn


class _KerasTokenizerShim:
    """Minimal stand-in so pickled Keras Tokenizer objects load without Keras."""


class _KerasUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if "Tokenizer" in name:
            return _KerasTokenizerShim
        return super().find_class(module, name)


def load_tokenizer(tokenizer_path: Path) -> dict:
    """Load vocabulary and tokenization config from a pickled Keras Tokenizer."""
    with open(tokenizer_path, "rb") as f:
        tok = _KerasUnpickler(f).load()

    word_index = dict(getattr(tok, "word_index", {}))
    num_words = getattr(tok, "num_words", None)
    if num_words is not None:
        word_index = {w: idx for w, idx in word_index.items() if idx < num_words}

    index_word = {idx: w for w, idx in word_index.items()}
    filters = getattr(tok, "filters", '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
    lower = getattr(tok, "lower", True)
    split = getattr(tok, "split", " ")

    return {
        "word_index": word_index,
        "index_word": index_word,
        "filters": filters,
        "lower": lower,
        "split": split,
        "num_words": num_words,
    }


def preprocess_and_tokenize(text: str, tok_data: dict) -> list[int]:
    """Normalize input text and convert it to a list of vocabulary token IDs."""
    if not text:
        return []

    cleaned = text.lower() if tok_data.get("lower", True) else text
    # Strip ASCII punctuation and outer curly quotes while preserving apostrophes inside words.
    cleaned = cleaned.translate(str.maketrans("", "", string.punctuation + "“”"))
    filters = tok_data.get("filters", "")
    if filters:
        cleaned = re.sub("[" + re.escape(filters) + "]", " ", cleaned)

    split_char = tok_data.get("split", " ") or None
    words = cleaned.split(split_char) if split_char != " " else cleaned.split()
    word_index = tok_data["word_index"]
    return [word_index[w] for w in words if w in word_index]


class NextWordLSTM(nn.Module):
    """Word-level LSTM language model for next-word prediction."""

    def __init__(self, vocab_size: int, embed_dim: int = 50, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        return self.fc(self.dropout(lstm_out))


def load_model_checkpoint(model_path: Path) -> NextWordLSTM:
    """Load a trained PyTorch NextWordLSTM checkpoint."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = NextWordLSTM(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config.get("dropout", 0.0),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict_next_words(
    model: NextWordLSTM,
    tok_data: dict,
    text: str,
    max_len: int = 745,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return the top-k predicted next words and their probabilities."""
    seq = preprocess_and_tokenize(text, tok_data)
    if not seq:
        return []

    if max_len and max_len > 1:
        seq = seq[-(max_len - 1) :]

    x = torch.tensor([seq], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)[0, -1]
        logits[0] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, min(top_k, probs.numel()))

    index_word = tok_data["index_word"]
    results = []
    for idx, prob in zip(top_indices.tolist(), top_probs.tolist()):
        word = index_word.get(idx)
        if word:
            results.append((word, prob))
    return results

