#!/usr/bin/env python3
"""Figures for Lecture 27 (Physics-informed networks and transformers).
Run from this directory; writes figures/*.png and prints the numbers quoted
in the speaker notes. The networks are trained by train_pinn.py and
train_transformer.py, which need PyTorch and write results/; this script
needs only numpy and matplotlib."""
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAPER = "#FAFAF7"; INK = "#182430"; MUTED = "#55636F"
V = ["#440154", "#365C8D", "#1FA187", "#A0DA39"]; ACCENT = "#C2410C"
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "font.size": 19, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.4, "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage{amsmath}",
})
def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

def box(ax, centre, text, width=2.3, height=0.9, face="#E6ECF2", size=17):
    x, y = centre
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.06",
                                facecolor=face, edgecolor=INK, linewidth=1.6, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=4)

def arrow(ax, start, end, color=MUTED, width=1.8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, color=color,
                                 linewidth=width, zorder=2))

# ===================================================== Part I: the oscillator
pinn = np.load("results/pinn.npz")
t, exact = pinn["t"], pinn["exact"]
GAMMA, OMEGA0 = float(pinn["gamma"]), float(pinn["omega0"])
print(f"[oscillator] gamma = {GAMMA}, omega0 = {OMEGA0}, network with {int(pinn['n_weights'])} weights, "
      f"equation enforced at {int(pinn['n_points'])} points")

# How the loss is built.
fig, ax = plt.subplots(figsize=(12.5, 3.4))
box(ax, (0.0, 0.0), r"time $t$", width=1.7)
box(ax, (3.0, 0.0), "network", width=2.0, face=PAPER)
box(ax, (6.2, 0.0), r"$u(t)$", width=1.5)
box(ax, (9.9, 0.0), r"$\dot u(t),\ \ddot u(t)$", width=2.6)
box(ax, (14.4, 0.0), r"$\ddot u + 2\gamma \dot u + \omega_0^2 u$", width=4.0, face="#F6E3D8")
for a, b in [((0.9, 0.0), (1.95, 0.0)), ((4.05, 0.0), (5.4, 0.0)), ((7.0, 0.0), (8.5, 0.0)), ((11.3, 0.0), (12.3, 0.0))]:
    arrow(ax, a, b)
ax.text(7.75, 0.75, "automatic\ndifferentiation", ha="center", va="bottom", fontsize=15, color=MUTED, linespacing=1.1)
ax.text(14.4, -1.05, "zero for a solution", ha="center", fontsize=16, color=ACCENT)
ax.set_xlim(-1.1, 16.7); ax.set_ylim(-1.5, 1.9); ax.set_aspect("equal"); ax.axis("off")
save(fig, "pinn_idea")

# The network at four moments of the training.
steps = pinn["snapshot_steps"]
fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), sharey=True)
for ax, step, curve in zip(axes, steps, pinn["snapshots"]):
    ax.plot(t, exact, color=MUTED, ls="--", lw=1.8, label="exact")
    ax.plot(t, curve, color=ACCENT, label="network")
    ax.set_title(f"step {step}" if step else "before training", fontsize=18)
    ax.set_xlabel(r"$t$"); ax.set_ylim(-1.05, 1.25)
    print(f"[training] step {step:5d}: largest error {np.max(np.abs(curve - exact)):.3f}")
axes[0].set_ylabel(r"$u$"); axes[0].legend(frameon=False, fontsize=14, loc="upper right")
save(fig, "pinn_training")
loss = pinn["loss_history"]
print(f"[training] loss {loss[0]:.2f} at the start and {loss[-1]:.1e} at the end")

# A few measurements: a plain network against a physics-informed one.
t_data, u_data, t_data_end = pinn["t_data"], pinn["u_data"], float(pinn["t_data_end"])
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2), sharey=True)
for ax, curve, title in zip(axes, [pinn["plain"], pinn["informed"]],
                            ["loss from the measurements only", "loss from the measurements and the equation"]):
    ax.axvspan(0.0, t_data_end, color="#E6ECF2", lw=0)
    ax.plot(t, exact, color=MUTED, ls="--", lw=1.8, label="true motion")
    ax.plot(t, curve, color=ACCENT, label="network")
    ax.plot(t_data, u_data, "o", color=INK, ms=6, label="measurements")
    ax.set_title(title, fontsize=17); ax.set_xlabel(r"$t$"); ax.set_ylim(-1.2, 1.3)
    inside = t <= t_data_end
    print(f"[few data] {title}: largest error {np.max(np.abs(curve - exact)[inside]):.3f} where there are data, "
          f"{np.max(np.abs(curve - exact)[~inside]):.3f} beyond")
axes[0].set_ylabel(r"$u$"); axes[1].legend(frameon=False, fontsize=14, loc="upper right")
save(fig, "pinn_data")

# The two coefficients of the equation during the training.
history = pinn["coefficient_history"]
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(history[:, 0], history[:, 2], color=V[1], label=r"$\omega_0$")
ax.axhline(OMEGA0, color=V[1], ls="--", lw=1.4)
ax.plot(history[:, 0], history[:, 1], color=ACCENT, label=r"$\gamma$")
ax.axhline(GAMMA, color=ACCENT, ls="--", lw=1.4)
ax.set_xlabel("training step"); ax.set_ylabel("coefficient"); ax.legend(frameon=False, fontsize=17, loc="center right")
save(fig, "pinn_coefficients")
print(f"[few data] {len(t_data)} measurements with noise {float(pinn['noise'])} on t < {t_data_end:g}; "
      f"found gamma = {history[-1, 1]:.3f} (true {GAMMA}) and omega0 = {history[-1, 2]:.3f} (true {OMEGA0})")

# ================================================ Part II: GPT-2 on one sentence
# Real tokens, probabilities and attention weights from the smallest GPT-2,
# written by gpt2_example.py.
gpt2 = json.load(open("results/gpt2.json"))
print(f"[GPT-2] {gpt2['n_weights']} weights, {gpt2['n_blocks']} blocks, vectors of length {gpt2['width']}, "
      f"{gpt2['vocabulary']} tokens, looks back over {gpt2['context']} tokens")

def token_row(ax, tokens, x0, y, size=17, highlight=(), pad=0.26, height=0.74, gap=0.16):
    """A row of token boxes; returns the centre of each."""
    x = x0; centres = []
    for token in tokens:
        text = token.strip()
        width = pad + 0.19 * len(text) * size / 17
        box(ax, (x + width / 2, y), text, width=width, height=height,
            face="#F6E3D8" if token in highlight else "#E6ECF2", size=size)
        centres.append(x + width / 2); x += width + gap
    return centres, x - gap

# The sentence cut into tokens, and two words that take several.
tokens = gpt2["tokens"]
fig, ax = plt.subplots(figsize=(13.5, 4.6))
split = [t for t in gpt2["splits"]["Gauss"]]
_, end1 = token_row(ax, tokens[:10], 0.0, 2.6, highlight=split)
_, end2 = token_row(ax, tokens[10:], 0.0, 1.5, highlight=split)
x = 0.0
for word in ["trapezoidal", "eigenvalue"]:
    ax.text(x, 0.0, word, ha="left", va="center", fontsize=17, color=MUTED)
    x += 0.2 * len(word) + 0.35
    arrow(ax, (x, 0.0), (x + 0.6, 0.0)); x += 0.8
    _, x = token_row(ax, gpt2["splits"][word], x, 0.0, highlight=gpt2["splits"][word])
    x += 1.1
ax.set_xlim(-0.2, max(end1, end2, x) + 0.2); ax.set_ylim(-0.6, 3.2); ax.set_aspect("equal"); ax.axis("off")
save(fig, "tf_tokens")
print(f"[tokens] the sentence is {len(tokens)} tokens; Gauss -> {gpt2['splits']['Gauss']}, "
      f"trapezoidal -> {gpt2['splits']['trapezoidal']}, eigenvalue -> {gpt2['splits']['eigenvalue']}")

# The probabilities of the next token.
prediction = gpt2["prediction"][:5][::-1]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
values = [p for _, p in prediction]
ax.barh(range(len(values)), values, color=[ACCENT if v == max(values) else V[1] for v in values])
ax.set_yticks(range(len(values))); ax.set_yticklabels([t.strip() for t, _ in prediction], fontsize=21)
ax.set_xlabel("probability of the next token"); ax.set_xlim(0, 0.8)
save(fig, "tf_next")
print("[next] " + ", ".join(f"{t!r} {p:.3f}" for t, p in gpt2["prediction"]))
for subject, guesses in gpt2["by_subject"].items():
    print(f"[subject] {subject}: " + ", ".join(f"{t!r} {p:.2f}" for t, p in guesses))

# Tokens as vectors (a sketch: the numbers in the strips mean nothing). The
# two directions are labelled: along the text, and inside one token.
sketch = np.random.default_rng(3)
N_CELLS = 7
fig, ax = plt.subplots(figsize=(11.5, 5.8))
shown = ["The", " comet", " that", r"$\cdots$", " said"]
names = [r"$\mathbf{x}_1$", r"$\mathbf{x}_2$", r"$\mathbf{x}_3$", "", r"$\mathbf{x}_n$"]
x = 0.0; strip_centres = []
for token, name in zip(shown, names):
    if token == r"$\cdots$":
        ax.text(x + 0.5, 3.6, token, ha="center", va="center", fontsize=22)
        ax.text(x + 0.5, 1.2, token, ha="center", va="center", fontsize=22)
        x += 1.6; continue
    box(ax, (x + 0.75, 3.6), token.strip(), width=1.5, height=0.74)
    arrow(ax, (x + 0.75, 3.15), (x + 0.75, 2.55))
    for k, value in enumerate(sketch.random(N_CELLS)):
        ax.add_patch(plt.Rectangle((x + 0.55, 2.4 - 0.34 * (k + 1)), 0.4, 0.34, facecolor=plt.cm.Blues(0.15 + 0.7 * value),
                                   edgecolor=INK, linewidth=0.8))
    ax.text(x + 0.75, -0.42, name, ha="center", va="center", fontsize=20)
    strip_centres.append(x + 0.75); x += 2.3
top, bottom = 2.4, 2.4 - 0.34 * N_CELLS
# Inside one token: the d numbers of its vector.
ax.annotate("", xy=(-0.55, bottom), xytext=(-0.55, top), arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=2.0))
ax.text(-0.8, 0.5 * (top + bottom), "the $d$ numbers\nof one vector", ha="right", va="center", fontsize=20, color=ACCENT, linespacing=1.2)
# Along the text: one vector for each token.
ax.annotate("", xy=(strip_centres[-1] + 0.5, -1.15), xytext=(strip_centres[0] - 0.5, -1.15),
            arrowprops=dict(arrowstyle="->", color=V[1], lw=2.0))
ax.text(0.5 * (strip_centres[0] + strip_centres[-1]), -1.6, r"position in the text, $i = 1, \dots, n$",
        ha="center", va="center", fontsize=20, color=V[1])
ax.set_xlim(-4.4, x + 0.2); ax.set_ylim(-2.1, 4.2); ax.set_aspect("equal"); ax.axis("off")
save(fig, "tf_vectors")

# Attention as a weighted average, with the real weights of one GPT-2 head
# for the token " it".
continued = gpt2["continued"]; attention = np.array(gpt2["attention"])
row = attention[-1]
print(f"[attention] block {gpt2['block']}, head {gpt2['head']}, from ' it': "
      + ", ".join(f"{continued[j]!r} {row[j]:.2f}" for j in np.argsort(row)[::-1][:6])
      + f"; {gpt2['n_heads_on_comet']} of {gpt2['n_heads']} heads put more than 0.1 on ' comet'")
fig, ax = plt.subplots(figsize=(15.5, 4.4))
centres, end = token_row(ax, continued, 0.0, 0.0, size=14, highlight=(" comet", " it"), pad=0.22, gap=0.12)
target = centres[-1]
for j, (centre, weight) in enumerate(zip(centres[:-1], row[:-1])):
    if weight < 0.02:
        continue
    ax.add_patch(FancyArrowPatch((centre, 0.45), (target - 0.03, 0.47), arrowstyle="-|>", mutation_scale=9 + 22 * weight,
                                 color=ACCENT, linewidth=0.7 + 12.0 * weight, alpha=0.3 + 0.7 * min(1.0, 2.2 * weight),
                                 zorder=2, connectionstyle="arc3,rad=-0.3"))
    ax.text(centre, -0.72, f"{weight:.2f}", ha="center", fontsize=14, color=ACCENT)
ax.set_xlim(-0.2, end + 0.2); ax.set_ylim(-1.1, 3.4); ax.set_aspect("equal"); ax.axis("off")
save(fig, "tf_attention_idea")

# Where a score comes from: a sketch in two dimensions.
fig, ax = plt.subplots(figsize=(7.0, 5.0))
def vector(angle, length, colour, label, offset=(0.0, 0.0), width=3.0):
    tip = (length * math.cos(math.radians(angle)), length * math.sin(math.radians(angle)))
    ax.add_patch(FancyArrowPatch((0.0, 0.0), tip, arrowstyle="-|>", mutation_scale=22, color=colour, linewidth=width, zorder=3))
    ax.text(tip[0] + offset[0], tip[1] + offset[1], label, fontsize=18, color=colour, ha="center", va="center")
vector(35, 2.6, ACCENT, r"$\mathbf{q}$ of \textit{it}", (0.55, 0.35))
vector(22, 2.3, V[1], r"$\mathbf{k}$ of \textit{comet}", (1.05, -0.12))
vector(112, 2.0, V[1], r"$\mathbf{k}$ of \textit{astronomers}", (-0.15, 0.36))
vector(205, 1.8, V[1], r"$\mathbf{k}$ of \textit{lost}", (-0.25, -0.38))
ax.text(4.55, 1.3, "large score", fontsize=15, color=MUTED, ha="center")
ax.text(-0.9, 2.7, "small score", fontsize=15, color=MUTED, ha="center")
ax.text(-1.9, -1.55, "negative score", fontsize=15, color=MUTED, ha="center")
ax.set_xlim(-3.3, 5.5); ax.set_ylim(-2.0, 3.1); ax.set_aspect("equal"); ax.axis("off")
save(fig, "tf_query_key")

# The whole pattern of that head: row i shows where token i looks.
n = len(continued)
fig, ax = plt.subplots(figsize=(7.6, 7.2))
ax.imshow(attention, cmap="Blues", vmin=0, vmax=0.6)
labels = [t.strip() for t in continued]
ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=13, rotation=90)
ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=13)
ax.tick_params(length=0); ax.spines[:].set_visible(False)
ax.add_patch(plt.Rectangle((-0.5, n - 1.5), n, 1.0, fill=False, edgecolor=ACCENT, linewidth=2.2))
ax.set_xlabel("looks at"); ax.set_ylabel("token")
save(fig, "tf_attention_map")
first = float(np.mean(attention[1:, 0]))
print(f"[attention] this head puts {first:.2f} of its weight on the first token, averaged over the other tokens")

# The transformer as a column of steps, read from the bottom up.
fig, ax = plt.subplots(figsize=(6.2, 8.0))
ax.add_patch(FancyBboxPatch((-2.35, 2.15), 4.7, 3.4, boxstyle="round,pad=0.08", facecolor="none",
                            edgecolor=MUTED, linewidth=1.4, linestyle="--", zorder=1))
ax.text(2.55, 3.85, "one block,\nrepeated", ha="left", va="center", fontsize=15, color=MUTED, linespacing=1.15)
rows = [(0.0, "tokens", PAPER), (1.3, "vectors $+$ positions", "#E6ECF2"), (3.0, "attention", "#F6E3D8"),
        (4.7, "plain network", "#E6ECF2"), (6.5, "vector of the last token", "#E6ECF2"),
        (7.8, "probabilities of the next token", PAPER)]
for y, text, face in rows:
    box(ax, (0.0, y), text, width=4.0 if y < 6.0 else 5.6, height=0.78, face=face, size=17)
for (y0, _, _), (y1, _, _) in zip(rows[:-1], rows[1:]):
    arrow(ax, (0.0, y0 + 0.47), (0.0, y1 - 0.47))
ax.set_xlim(-3.2, 4.6); ax.set_ylim(-0.7, 8.5); ax.set_aspect("equal"); ax.axis("off")
save(fig, "tf_block")

# ==================================== Part II: the small model trained here
tf = json.load(open("results/transformer.json"))
print(f"[small model] {tf['n_weights']} weights; text of {tf['n_decks']} decks, {tf['n_characters_of_text']} characters, "
      f"{tf['n_words_of_text']} words, {len(tf['characters'])} different characters; {tf['n_steps']} training steps")
print(f"[small model] loss on held-out text {tf['held_out_loss']:.3f}; equal probabilities would give "
      f"{math.log(len(tf['characters'])):.3f}")
for step, value in tf["held_out_history"]:
    print(f"[small model] step {int(step):5d}: held-out loss {value:.3f}")
