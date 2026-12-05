"""Train the PyTorch NextWordLSTM model on qoute_dataset.csv and save lstm_model.pt."""

from pathlib import Path
import random
import time
import pandas as pd
import torch
import torch.nn as nn

from model_utils import NextWordLSTM, load_tokenizer, preprocess_and_tokenize

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "qoute_dataset.csv"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MODEL_PATH = BASE_DIR / "lstm_model.pt"

CHUNK_LEN = 48
BATCH_SIZE = 64
EPOCHS = 25
EMBED_DIM = 50
HIDDEN_DIM = 128
LR = 5e-3
SEED = 42


def build_sequences(tok_data: dict) -> list[list[int]]:
    df = pd.read_csv(DATASET_PATH)
    quotes = df["quote"].dropna().astype(str).tolist()
    seqs: list[list[int]] = []

    for quote in quotes:
        tokens = preprocess_and_tokenize(quote, tok_data)
        if len(tokens) < 2:
            continue
        for start in range(0, len(tokens) - 1, CHUNK_LEN // 2):
            chunk = tokens[start : start + CHUNK_LEN]
            if len(chunk) >= 2:
                seqs.append(chunk)
            if start + CHUNK_LEN >= len(tokens):
                break
    return seqs


def iter_length_bucketed_batches(seqs: list[list[int]], batch_size: int):
    # Sort by length with small random noise so padding per batch stays minimal.
    noisy = sorted(seqs, key=lambda s: len(s) + random.randint(0, 4))
    batches = [noisy[i : i + batch_size] for i in range(0, len(noisy), batch_size)]
    random.shuffle(batches)
    for batch in batches:
        max_t = max(len(s) - 1 for s in batch)
        x = torch.zeros((len(batch), max_t), dtype=torch.long)
        y = torch.zeros((len(batch), max_t), dtype=torch.long)
        for i, s in enumerate(batch):
            length = len(s) - 1
            x[i, :length] = torch.tensor(s[:-1], dtype=torch.long)
            y[i, :length] = torch.tensor(s[1:], dtype=torch.long)
        yield x, y


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)

    tok_data = load_tokenizer(TOKENIZER_PATH)
    vocab_size = max(tok_data["word_index"].values()) + 1
    seqs = build_sequences(tok_data)
    print(f"Loaded {len(seqs)} training chunks, vocab_size={vocab_size}", flush=True)

    model = NextWordLSTM(vocab_size=vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for bx, by in iter_length_bucketed_batches(seqs, BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits.view(-1, vocab_size), by.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:2d}/{EPOCHS} | loss={total_loss / steps:.4f} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    checkpoint = {
        "config": {
            "vocab_size": vocab_size,
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "dropout": 0.2,
        },
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}", flush=True)


if __name__ == "__main__":
    main()

