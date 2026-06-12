import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import math
from collections import Counter
from attention import SingleHeadAttention


# ── Hyperparameters ───────────────────────────────────────────────────────────

MAX_LEN    = 32       # truncate/pad all sentences to this length
D_MODEL    = 64       # embedding dimension
D_K        = 16       # query/key dimension
D_V        = 16       # value dimension
N_CLASSES  = 2        # positive / negative
BATCH      = 64
EPOCHS     = 20
LR         = 1e-3
MIN_FREQ   = 150        # ignore words that appear less than this in training set
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GLOVE_PATH = "data/glove.6B.50d.txt"


# ── Vocabulary ────────────────────────────────────────────────────────────────

class Vocabulary:
    def __init__(self, min_freq=MIN_FREQ):
        self.min_freq  = min_freq
        self.token2idx = {"<pad>": 0, "<unk>": 1}
        self.idx2token = {0: "<pad>", 1: "<unk>"}

    def build(self, sentences):
        counts = Counter(w for s in sentences for w in s.lower().split())
        for word, freq in counts.items():
            if freq >= self.min_freq and word not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[word] = idx
                self.idx2token[idx]  = word

    def encode(self, sentence, max_len):
        tokens = sentence.lower().split()[:max_len]
        ids    = [self.token2idx.get(w, 1) for w in tokens]   # 1 = <unk>
        ids   += [0] * (max_len - len(ids))                   # 0 = <pad>
        return ids

    def __len__(self):
        return len(self.token2idx)


# ── Dataset ───────────────────────────────────────────────────────────────────

class SSTDataset(Dataset):
    def __init__(self, hf_split, vocab, max_len):
        self.data    = hf_split
        self.vocab   = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item    = self.data[idx]
        ids     = self.vocab.encode(item["text"], self.max_len)
        label   = item["label"]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


# ── Model ─────────────────────────────────────────────────────────────────────

class AttentionClassifier(nn.Module):
    def __init__(self, vocab_size, d_model, d_k, d_v, n_classes, max_len, dropout=0.2,
                 pretrained_embeddings = None):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos   = nn.Embedding(max_len, d_model)
        self.attn  = SingleHeadAttention(d_model, d_k, d_v, dropout=dropout)
        self.norm  = nn.LayerNorm(d_v)
        self.drop  = nn.Dropout(dropout)
        self.head  = nn.Linear(d_v, n_classes)
        if pretrained_embeddings is not None:
            self.embed.weight = nn.Parameter(pretrained_embeddings)

    def forward(self, token_ids, padding_mask=None):
        B, T      = token_ids.shape
        positions = torch.arange(T, device=token_ids.device).unsqueeze(0)
        x         = self.embed(token_ids) + self.pos(positions)   # (B, T, d_model)
        x, weights, _ = self.attn(x, mask=padding_mask)           # (B, T, d_v)
        x         = self.norm(x)
        x         = x.mean(dim=1)                                  # mean pool over T
        x         = self.drop(x)
        logits    = self.head(x)                                   # (B, n_classes)
        return logits, weights


def build_padding_mask(token_ids):
    """True where token is <pad> — these positions are masked out."""
    # shape: (B, 1, T) → broadcasts to (B, T, T) inside attention
    pad_mask = (token_ids == 0).unsqueeze(1)
    return pad_mask

# ── Training loop ─────────────────────────────────────────────────────────────

def train(model, loader, optimiser, criterion):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for ids, labels in loader:
        ids, labels = ids.to(DEVICE), labels.to(DEVICE)
        mask        = build_padding_mask(ids)
        optimiser.zero_grad()
        logits, _   = model(ids, padding_mask=mask)
        loss        = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        total_loss    += loss.item() * len(labels)
        total_correct += (logits.argmax(dim=-1) == labels).sum().item()
        total         += len(labels)
    return total_loss / total, total_correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for ids, labels in loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            mask        = build_padding_mask(ids)
            logits, _   = model(ids, padding_mask=mask)
            loss        = criterion(logits, labels)
            total_loss    += loss.item() * len(labels)
            total_correct += (logits.argmax(dim=-1) == labels).sum().item()
            total         += len(labels)
    return total_loss / total, total_correct / total


# ── Interpretability: attention highlight plot ─────────────────────────────────

def plot_attention_highlight(model, vocab, sentences, max_len, save_path="attention_highlight.png"):
    """
    For each sentence, show a horizontal bar where colour intensity
    reflects how much attention the model paid to each word.
    """
    model.eval()
    LABEL_NAMES = ["NEGATIVE", "POSITIVE"]
    LABEL_COLS  = ["#e74c3c", "#2ecc71"]

    fig, axes = plt.subplots(len(sentences), 1, figsize=(12, 2.2 * len(sentences)))
    if len(sentences) == 1:
        axes = [axes]
    fig.suptitle("Attention Highlights — What the model focused on", fontsize=14, fontweight="bold")

    for ax, sentence in zip(axes, sentences):
        ids    = torch.tensor([vocab.encode(sentence, max_len)], dtype=torch.long).to(DEVICE)
        mask   = build_padding_mask(ids)

        with torch.no_grad():
            logits, weights = model(ids, padding_mask=mask)

        probs      = F.softmax(logits, dim=-1)[0]
        pred_idx   = probs.argmax().item()
        confidence = probs[pred_idx].item()

        # mean attention over all query positions → one weight per key token
        attn = weights[0].mean(dim=0).cpu().numpy()   # (T,)

        words = sentence.lower().split()[:max_len]
        n     = len(words)
        attn  = attn[:n]
        attn  = attn / (attn.max() + 1e-9)            # normalise to [0, 1] for colour

        # draw one rectangle per word, coloured by attention weight
        col      = LABEL_COLS[pred_idx]
        x_cursor = 0.0
        for word, weight in zip(words, attn):
            width = len(word) * 0.018 + 0.04           # proportional to word length
            rect  = mpatches.FancyBboxPatch(
                (x_cursor, 0.2), width, 0.6,
                boxstyle="round,pad=0.01",
                facecolor=col,
                alpha=float(0.15 + 0.85 * weight),     # low attention = faint
                edgecolor="none"
            )
            ax.add_patch(rect)
            ax.text(x_cursor + width / 2, 0.5, word,
                    ha="center", va="center", fontsize=11,
                    fontweight="bold" if weight > 0.6 else "normal",
                    color="black")
            x_cursor += width + 0.015

        ax.set_xlim(0, x_cursor)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(
            f'Prediction: {LABEL_NAMES[pred_idx]}  (confidence: {confidence:.0%})',
            loc="left", fontsize=10, color=col, fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved → {save_path}")


# ── Loss + accuracy curves ────────────────────────────────────────────────────

def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training Curves", fontsize=14, fontweight="bold")

    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, marker="o", label="Train", color="#4C72B0")
    ax1.plot(epochs, val_losses,   marker="o", label="Val",   color="#DD8452")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in train_accs], marker="o", label="Train", color="#4C72B0")
    ax2.plot(epochs, [a * 100 for a in val_accs],   marker="o", label="Val",   color="#DD8452")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → training_curves.png")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # load data
    print("Loading dataset...")
    raw       = load_dataset("fancyzhx/yelp_polarity")
    train_raw = raw["train"].shuffle(seed=42).select(range(350000))
    val_raw   = raw["test"].shuffle(seed=42).select(range(10000))

    # build vocab from training sentences only
    vocab = Vocabulary(min_freq=MIN_FREQ)
    vocab.build([item["text"] for item in train_raw])
    print(f"Vocabulary size: {len(vocab)}")

    # datasets + loaders
    train_ds = SSTDataset(train_raw, vocab, MAX_LEN)
    val_ds   = SSTDataset(val_raw,   vocab, MAX_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH)

    # model
    model     = AttentionClassifier(len(vocab), D_MODEL, D_K, D_V, N_CLASSES, MAX_LEN).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=2, gamma=0.5)

    print(f"Training on {DEVICE} for {EPOCHS} epochs...\n")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} {'Train Acc':>10} {'Val Acc':>8}")
    print("-" * 50)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    best_val_loss = float('inf')
    patience      = 2
    strikes       = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train(model, train_loader, optimiser, criterion)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)
        scheduler.step()

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        train_accs.append(tr_acc)
        val_accs.append(vl_acc)

        print(f"{epoch:>5} {tr_loss:>11.4f} {vl_loss:>9.4f} {tr_acc:>9.1%} {vl_acc:>8.1%}")

        # early stopping
        if (vl_loss + 1e-2) < best_val_loss:
            best_val_loss = vl_loss
            strikes       = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            strikes += 1
            print(f"          no improvement ({strikes}/{patience})")
            if strikes >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # load best model before plotting and inference
    model.load_state_dict(torch.load("best_model.pt", weights_only=True))
    print(f"Loaded best model (val loss: {best_val_loss:.4f})")

    # training curves
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)

    # attention highlight on hand-picked examples
    demo_sentences = [
    # clear positives
    "the food was absolutely delicious and the service was outstanding",
    "best restaurant i have ever been to in my entire life",
    "never disappointing always fresh and incredibly tasty",

    # clear negatives
    "terrible service and the food was completely cold and tasteless",
    "nothing about this place works the food is awful",
    "barely edible and completely overpriced would never return",

    # hard cases — negation
    "not the worst burger i have had but nothing special",
    "no amount of good decor could save this disappointing meal",
    "hardly the masterpiece the reviews claim it to be",
    "not without its flaws but the pasta was deeply satisfying",
    ]
    plot_attention_highlight(model, vocab, demo_sentences, MAX_LEN)