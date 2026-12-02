#!/usr/bin/env python3
"""Trains the small transformer of Lecture 27 on the text of the course's own
lecture decks, one character at a time, and writes results/transformer.json
and results/transformer.npz, which make_figures.py reads. Needs PyTorch.

The model is a standard decoder-only transformer: token and position
embeddings, N_LAYERS blocks of causal self-attention followed by a two-layer
network, and a final layer that gives one score per character."""
import glob
import html
import json
import math
import re
import time
import numpy as np
import torch
import torch.nn.functional as F

SEED = 27
CONTEXT = 128          # characters the model can look back over
WIDTH = 128            # length of the vector that stands for one character
N_HEADS = 4
N_LAYERS = 4
BATCH = 64
RATE = 1.0e-3
N_STEPS = 1500
SAMPLE_STEPS = [0, 100, 500, 1500]
CHECK_EVERY = 250       # steps between checks on text the model never trains on
SAMPLE_LENGTH = 240
PROMPT = "The "
ATTENTION_TEXT = "The error of the trapezoidal rule falls as the step gets smaller"
NEXT_PROMPTS = ["The energy of the s", "The error of the trapezoidal rule falls as the step gets sma"]

# ------------------------------------------------------------- the text
def deck_text(path):
    """The prose of one deck: slides and speaker notes, without markup,
    formulas or code."""
    s = open(path, encoding="utf-8").read()
    s = s[s.index('<div class="slides">'):s.index('<div class="deck-footer">')]
    s = re.sub(r"<pre.*?</pre>|<code.*?</code>|<script.*?</script>|<table.*?</table>", " ", s, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\$\$.*?\$\$|\$[^$]*\$", " ", s, flags=re.S)       # formulas
    s = s.replace("’", "'").replace("–", "-").replace("·", " ")
    s = re.sub(r"[^A-Za-z0-9 .,;:'()?!\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

decks = sorted(glob.glob("../Lecture */index.html"))
decks = [d for d in decks if "Lecture 27" not in d]
text = " ".join(deck_text(d) for d in decks)
characters = sorted(set(text))
index_of = {c: i for i, c in enumerate(characters)}
data = torch.tensor([index_of[c] for c in text])
n_train = int(0.95 * len(data))
print(f"[text] {len(decks)} decks, {len(text)} characters, {len(text.split())} words, {len(characters)} different characters")

torch.manual_seed(SEED)
def batch(split):
    source = data[:n_train] if split == "train" else data[n_train:]
    start = torch.randint(len(source) - CONTEXT - 1, (BATCH,))
    x = torch.stack([source[i:i + CONTEXT] for i in start])
    y = torch.stack([source[i + 1:i + CONTEXT + 1] for i in start])
    return x, y

# ------------------------------------------------------------ the model
class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.query = torch.nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = torch.nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = torch.nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = torch.nn.Linear(WIDTH, WIDTH)
        self.weights = None                      # kept for the figures
    def forward(self, x):
        B, T, _ = x.shape
        def heads(z):
            return z.view(B, T, N_HEADS, WIDTH // N_HEADS).transpose(1, 2)
        q, k, v = heads(self.query(x)), heads(self.key(x)), heads(self.value(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(WIDTH // N_HEADS)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))   # no looking ahead
        self.weights = F.softmax(scores, dim=-1)
        z = (self.weights @ v).transpose(1, 2).reshape(B, T, WIDTH)
        return self.out(z)

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(WIDTH)
        self.attention = Attention()
        self.norm2 = torch.nn.LayerNorm(WIDTH)
        self.network = torch.nn.Sequential(
            torch.nn.Linear(WIDTH, 4 * WIDTH), torch.nn.GELU(), torch.nn.Linear(4 * WIDTH, WIDTH))
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.network(self.norm2(x))

class Transformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.token = torch.nn.Embedding(len(characters), WIDTH)
        self.position = torch.nn.Embedding(CONTEXT, WIDTH)
        self.blocks = torch.nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.norm = torch.nn.LayerNorm(WIDTH)
        self.scores = torch.nn.Linear(WIDTH, len(characters))
    def forward(self, tokens):
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.scores(self.norm(x))

model = Transformer()
n_weights = sum(p.numel() for p in model.parameters())
print(f"[model] {N_LAYERS} blocks, {N_HEADS} heads, width {WIDTH}, context {CONTEXT}: {n_weights} weights")

@torch.no_grad()
def write(prompt, length, temperature=0.8):
    torch.manual_seed(SEED)
    tokens = torch.tensor([[index_of[c] for c in prompt]])
    for _ in range(length):
        scores = model(tokens[:, -CONTEXT:])[0, -1] / temperature
        tokens = torch.cat([tokens, torch.multinomial(F.softmax(scores, dim=-1), 1)[None]], dim=1)
    return "".join(characters[i] for i in tokens[0])

@torch.no_grad()
def held_out_loss():
    return float(np.mean([F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                          for x, y in (batch("held out") for _ in range(20))]))

# ----------------------------------------------------------- the training
optimizer = torch.optim.AdamW(model.parameters(), lr=RATE)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, N_STEPS)
samples, loss_history, held_out_history = {}, [], []
start = time.time()
for step in range(N_STEPS + 1):
    if step in SAMPLE_STEPS:
        samples[step] = write(PROMPT, SAMPLE_LENGTH)
        print(f"[step {step}] held-out loss {held_out_loss():.3f}, {time.time() - start:.0f} s: {samples[step][:100]!r}", flush=True)
    if step % CHECK_EVERY == 0:
        held_out_history.append((step, held_out_loss()))
        if step not in SAMPLE_STEPS:
            print(f"[step {step}] held-out loss {held_out_history[-1][1]:.3f}, {time.time() - start:.0f} s", flush=True)
    if step == N_STEPS:
        break
    x, y = batch("train")
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss_history.append(loss.item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    schedule.step()

# ------------------------------------------------- what the figures need
with torch.no_grad():
    tokens = torch.tensor([[index_of[c] for c in ATTENTION_TEXT]])
    model(tokens)
    attention = np.array([block.attention.weights[0].numpy() for block in model.blocks])   # layer, head, to, from
    next_probabilities = {}
    for prompt in NEXT_PROMPTS:
        p = F.softmax(model(torch.tensor([[index_of[c] for c in prompt]]))[0, -1], dim=-1).numpy()
        next_probabilities[prompt] = {characters[i]: float(p[i]) for i in np.argsort(p)[::-1][:6]}
        print(f"[next] {prompt!r}: " + ", ".join(f"{c!r} {q:.2f}" for c, q in next_probabilities[prompt].items()))
    embedding = model.token.weight.numpy().copy()
final_loss = held_out_loss()
print(f"[done] held-out loss {final_loss:.3f}; a uniform guess over {len(characters)} characters gives {math.log(len(characters)):.3f}")

json.dump({"characters": characters, "samples": {str(k): v for k, v in samples.items()},
           "loss_history": loss_history, "held_out_history": held_out_history, "held_out_loss": final_loss, "n_weights": n_weights,
           "n_characters_of_text": len(text), "n_words_of_text": len(text.split()), "n_decks": len(decks),
           "attention_text": ATTENTION_TEXT, "next_probabilities": next_probabilities,
           "context": CONTEXT, "width": WIDTH, "n_heads": N_HEADS, "n_layers": N_LAYERS, "n_steps": N_STEPS},
          open("results/transformer.json", "w"), indent=1)
np.savez("results/transformer.npz", attention=attention, embedding=embedding)
torch.save(model.state_dict(), "results/transformer_weights.pt")
