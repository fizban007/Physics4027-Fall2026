#!/usr/bin/env python3
"""Figures for Lecture 26 (Neural networks and automatic differentiation).
Run from this directory; writes figures/*.png and prints the numbers quoted
in the speaker notes."""
import math
import time
import numpy as np
import scipy.optimize
import scipy.special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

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

rng = np.random.default_rng(4027)

# ------------------------------------------------------------ the network
def step(z):
    """The smooth step used by every unit."""
    return scipy.special.expit(z)

def new_network(sizes, generator):
    """Random weights and zero offsets for layers of the given sizes."""
    return [(generator.normal(0.0, 1.0 / math.sqrt(m), (n, m)), np.zeros(n))
            for m, n in zip(sizes[:-1], sizes[1:])]

def pack(params):
    return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in params])

def unpack(flat, sizes):
    params, at = [], 0
    for m, n in zip(sizes[:-1], sizes[1:]):
        W = flat[at:at + n * m].reshape(n, m); at += n * m
        b = flat[at:at + n]; at += n
        params.append((W, b))
    return params

def forward(params, X, output):
    """Outputs of every layer, the inputs first. The last layer is a smooth
    step for a probability ("step") or a plain sum for a curve ("linear")."""
    outputs = [X]
    for k, (W, b) in enumerate(params):
        z = outputs[-1] @ W.T + b
        last = k == len(params) - 1
        outputs.append(z if (last and output == "linear") else step(z))
    return outputs

def cost(params, X, y, output):
    return np.mean((forward(params, X, output)[-1][:, 0] - y) ** 2)

def cost_and_gradient(params, X, y, output):
    """Reverse mode by hand: one forward pass that keeps every layer's
    output, and one backward pass that carries the sensitivities."""
    outputs = forward(params, X, output)
    p = outputs[-1][:, 0]
    value = np.mean((p - y) ** 2)
    delta = (2.0 * (p - y) / len(y))[:, None]            # d cost / d output
    if output == "step":
        delta = delta * (p * (1.0 - p))[:, None]         # through the last step
    gradient = []
    for k in reversed(range(len(params))):
        W, b = params[k]
        gradient.append((delta.T @ outputs[k], delta.sum(axis=0)))
        if k > 0:
            a = outputs[k]
            delta = (delta @ W) * a * (1.0 - a)          # through the layer below
    return value, gradient[::-1]

def train(sizes, X, y, output, restarts, generator):
    """Best of several L-BFGS runs from random starts, using the gradient."""
    def fun(flat):
        value, gradient = cost_and_gradient(unpack(flat, sizes), X, y, output)
        return value, pack(gradient)
    best = None
    for _ in range(restarts):
        result = scipy.optimize.minimize(fun, pack(new_network(sizes, generator)), jac=True,
                                         method="L-BFGS-B", options={"maxiter": 5000})
        if best is None or result.fun < best.fun:
            best = result
    return unpack(best.x, sizes), best.fun

def n_parameters(sizes):
    return sum(n * m + n for m, n in zip(sizes[:-1], sizes[1:]))

# ------------------------------------------------------- drawing helpers
def node(ax, xy, text, radius=0.32, face=PAPER, edge=INK, size=19):
    ax.add_patch(Circle(xy, radius, facecolor=face, edgecolor=edge, linewidth=1.8, zorder=3))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=size, zorder=4)

def arrow(ax, start, end, color=MUTED, width=1.6, shrink=20, curve=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16, color=color,
                                 linewidth=width, shrinkA=shrink, shrinkB=shrink, zorder=2,
                                 connectionstyle=f"arc3,rad={curve}"))

def draw_network(ax, sizes, x_gap=2.2, y_gap=1.0, radius=0.3, color=MUTED, labels=None):
    """Layers of units with every unit joined to every unit of the next layer."""
    positions = []
    for k, n in enumerate(sizes):
        positions.append([(k * x_gap, (i - (n - 1) / 2) * y_gap) for i in range(n)][::-1])
    for left, right in zip(positions[:-1], positions[1:]):
        for p in left:
            for q in right:
                arrow(ax, p, q, color=color, width=1.0, shrink=13, style="-")
    for k, layer in enumerate(positions):
        for i, p in enumerate(layer):
            text = labels[k][i] if labels and labels[k] else ""
            node(ax, p, text, radius=radius, size=17)
    ax.set_aspect("equal"); ax.axis("off")
    height = (max(sizes) - 1) / 2 * y_gap + 0.6
    ax.set_xlim(-0.8, (len(sizes) - 1) * x_gap + 0.8); ax.set_ylim(-height, height)
    return positions

# ============================================================ the comets
# Units with GM = 1. A comet at distance r with speed v is bound when its
# energy v^2/2 - 1/r is negative. The network is given r, v and the label only.
N_COMETS = 400
def comets(n, generator):
    r = generator.uniform(0.5, 3.0, n); v = generator.uniform(0.0, 2.2, n)
    return np.column_stack([r, v]), (0.5 * v ** 2 - 1.0 / r < 0.0).astype(float)
X_comet, y_comet = comets(N_COMETS, rng)
print(f"[comets] {N_COMETS} comets, {int(y_comet.sum())} bound and {int(N_COMETS - y_comet.sum())} unbound")

def draw_comets(ax):
    bound = y_comet > 0.5
    ax.plot(X_comet[bound, 0], X_comet[bound, 1], "o", ms=5, color=V[1], label="comes back")
    ax.plot(X_comet[~bound, 0], X_comet[~bound, 1], "o", ms=5, color=ACCENT, mfc="none", mew=1.4,
            label="escapes")
    ax.set_xlabel(r"distance $r$"); ax.set_ylabel(r"speed $v$")
    ax.set_xlim(0.45, 3.05); ax.set_ylim(-0.05, 2.25)

fig, ax = plt.subplots(figsize=(7.2, 5.4))
draw_comets(ax)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=17,
          handletextpad=0.2, columnspacing=1.5)
save(fig, "comet_data")

# ============================================================== one unit
fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
node(left, (0.0, 0.0), r"$x$")
arrow(left, (0.0, 0.0), (2.6, 0.0), shrink=24)
left.text(1.2, 0.28, r"weight $w$", ha="center", fontsize=17, color=MUTED)
node(left, (2.6, 0.0), r"$\sigma$", radius=0.5, face="#E6ECF2")
arrow(left, (2.6, 0.0), (4.6, 0.0), shrink=30)
left.text(4.75, 0.0, r"$a$", va="center", fontsize=21)
left.text(2.6, -0.95, r"offset $b$", ha="center", fontsize=17, color=MUTED)
left.set_xlim(-0.6, 5.2); left.set_ylim(-1.5, 1.5); left.set_aspect("equal"); left.axis("off")
x = np.linspace(-4, 4, 400)
for (w, b), color, style in zip([(1.0, 0.0), (4.0, 0.0), (4.0, -8.0), (-2.0, -4.0)],
                                [V[1], V[2], ACCENT, MUTED], ["-", "-", "-", "--"]):
    right.plot(x, step(w * x + b), color=color, ls=style, label=rf"$w = {w:g},\ b = {b:g}$")
right.set_xlabel(r"input $x$"); right.set_ylabel(r"output $a$")
right.legend(frameon=False, fontsize=15, loc="center left", bbox_to_anchor=(1.0, 0.5))
save(fig, "unit")

# ====================================================== a unit with two inputs
# The best single unit for the comets: its output is a smooth step across a
# straight line in the (r, v) plane.
ONE_UNIT_SIZES = [2, 1]
unit_params, unit_cost = train(ONE_UNIT_SIZES, X_comet, y_comet, "step", 5, np.random.default_rng(3))
(w_r, w_v), offset = unit_params[0][0][0], unit_params[0][1][0]
unit_right = np.mean((forward(unit_params, X_comet, "step")[-1][:, 0] > 0.5) == (y_comet > 0.5))
print(f"[two inputs] best single unit: w_r = {w_r:.2f}, w_v = {w_v:.2f}, b = {offset:.2f}, "
      f"cost {unit_cost:.3f}, {100 * unit_right:.0f}% of the {N_COMETS} comets right")
fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})
for p, name, w in zip([(0.0, 0.8), (0.0, -0.8)], [r"$r$", r"$v$"], [r"$w_1$", r"$w_2$"]):
    node(left, p, name)
    arrow(left, p, (2.6, 0.0), shrink=24)
    left.text(1.15, p[1] * 0.62 + 0.26 * np.sign(p[1]), w, ha="center", va="center", fontsize=17, color=MUTED)
node(left, (2.6, 0.0), r"$\sigma$", radius=0.5, face="#E6ECF2")
arrow(left, (2.6, 0.0), (4.6, 0.0), shrink=30)
left.text(4.75, 0.0, r"$a$", va="center", fontsize=21)
left.text(2.6, -0.95, r"offset $b$", ha="center", fontsize=17, color=MUTED)
left.set_xlim(-0.6, 5.2); left.set_ylim(-1.6, 1.6); left.set_aspect("equal"); left.axis("off")
rr, vv = np.meshgrid(np.linspace(0.45, 3.05, 200), np.linspace(-0.05, 2.25, 200))
aa = forward(unit_params, np.column_stack([rr.ravel(), vv.ravel()]), "step")[-1][:, 0].reshape(rr.shape)
shade = right.contourf(rr, vv, aa, levels=np.linspace(0, 1, 11), cmap="Greys_r", alpha=0.55)
draw_comets(right)
right.contour(rr, vv, aa, levels=[0.5], colors=[INK], linewidths=3.0)
fig.colorbar(shade, ax=right, label=r"output $a$", ticks=[0, 0.5, 1])
save(fig, "unit_two_inputs")

# ================================================ steps, bumps, and a curve
def target(x):
    return np.sin(2.2 * x) * np.exp(-0.15 * x ** 2) + 0.2 * x

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4))
SHARP = 12.0
up = step(SHARP * (x + 1.0)); down = step(SHARP * (x - 1.0))
left.plot(x, up, color=V[1], label="unit 1")
left.plot(x, -down, color=V[2], label=r"$-$ unit 2")
left.plot(x, up - down, color=ACCENT, lw=3.2, label="sum")
left.set_xlabel(r"$x$"); left.legend(frameon=False, fontsize=16, loc="lower left")
N_BUMPS = 12
edges = np.linspace(-3, 3, N_BUMPS + 1); centres = 0.5 * (edges[1:] + edges[:-1])
xx = np.linspace(-3, 3, 600)
staircase = sum(target(c) * (step(40 * (xx - a)) - step(40 * (xx - b)))
                for c, a, b in zip(centres, edges[:-1], edges[1:]))
right.plot(xx, target(xx), color=INK, lw=1.8, label="curve")
right.plot(xx, staircase, color=ACCENT, label=rf"{N_BUMPS} bumps")
right.set_xlabel(r"$x$"); right.legend(frameon=False, fontsize=16, loc="upper left")
save(fig, "bumps")
print(f"[bumps] a bump is two units, so {N_BUMPS} bumps use {2 * N_BUMPS} units")

# ============================================================ the network
fig, ax = plt.subplots(figsize=(8.6, 4.6))
draw_network(ax, [2, 4, 4, 1], labels=[[r"$r$", r"$v$"], None, None, [r"$p$"]])
for xpos, text in zip([0.0, 3.3, 6.6], ["inputs", "hidden layers", "output"]):
    ax.text(xpos, -2.45, text, ha="center", fontsize=17, color=MUTED)
ax.set_ylim(-2.8, 2.1)
save(fig, "network")
print(f"[network] the drawn network 2-4-4-1 has {n_parameters([2, 4, 4, 1])} weights and offsets")

# ================================================= what a network can fit
X_curve = np.linspace(-3, 3, 40)[:, None]
y_curve = target(X_curve[:, 0]) + rng.normal(0.0, 0.05, 40)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), sharey=True)
for ax, hidden in zip(axes, [1, 3, 10]):
    sizes = [1, hidden, 1]
    params, final = train(sizes, X_curve, y_curve, "linear", 30, rng)
    ax.plot(X_curve[:, 0], y_curve, "o", ms=5, color=MUTED)
    ax.plot(xx, forward(params, xx[:, None], "linear")[-1][:, 0], color=ACCENT)
    ax.set_title(f"{hidden} hidden unit" + ("s" if hidden > 1 else ""), fontsize=19)
    ax.set_xlabel(r"$x$")
    print(f"[fit] {hidden:2d} hidden units, {n_parameters(sizes):2d} parameters: rms misfit {math.sqrt(final):.3f}")
save(fig, "capacity")

# ======================================== training the comet classifier
COMET_SIZES = [2, 16, 16, 1]
n_weights = n_parameters(COMET_SIZES)
print(f"[comet net] sizes {COMET_SIZES}: {n_weights} weights and offsets")

# The cost of the smallest possible classifier, one unit with one input, as
# a landscape over its weight and its offset, with a path that always steps
# against the gradient. The comets are reduced to one number, v^2 r, and a
# comet is bound when it is below 2.
u_one = (X_comet[:, 1] ** 2 * X_comet[:, 0])[:, None]
ONE_UNIT = [1, 1]
def one_unit_cost(w, b):
    return cost([(np.array([[w]]), np.array([b]))], u_one, y_comet, "step")
ws = np.linspace(-6.5, 1.0, 151); bs = np.linspace(-1.0, 11.5, 151)
surface = np.array([[one_unit_cost(w, b) for w in ws] for b in bs])
RATE = 1.0
N_STEPS = 4000
point = np.array([0.5, 1.0]); path = [point.copy()]
for it in range(N_STEPS):
    value, gradient = cost_and_gradient([(np.array([[point[0]]]), np.array([point[1]]))], u_one, y_comet, "step")
    point = point - RATE * np.array([gradient[0][0][0, 0], gradient[0][1][0]])
    path.append(point.copy())
path = np.array(path)
print(f"[landscape] one unit on v^2 r: cost {one_unit_cost(*path[0]):.3f} at the start (w, b) = (0.5, 1), "
      f"{one_unit_cost(*path[-1]):.4f} after {N_STEPS} steps of rate {RATE} at (w, b) = "
      f"({path[-1][0]:.2f}, {path[-1][1]:.2f}); the unit switches at v^2 r = {-path[-1][1] / path[-1][0]:.2f}")
fig, ax = plt.subplots(figsize=(7.4, 5.2))
contours = ax.contourf(ws, bs, surface, levels=14, cmap="Blues_r")
ax.contour(ws, bs, surface, levels=14, colors=[PAPER], linewidths=0.6)
ax.plot(path[:, 0], path[:, 1], "-", color=ACCENT, lw=2.6)
ax.plot(path[::200, 0], path[::200, 1], "o", color=ACCENT, ms=5)
ax.plot(*path[0], "o", color=ACCENT, ms=10, mec=PAPER)
ax.set_xlabel(r"weight $w$"); ax.set_ylabel(r"offset $b$")
fig.colorbar(contours, ax=ax, label="cost")
save(fig, "landscape")

# The trained classifier against the exact boundary v = sqrt(2/r).
comet_params, comet_cost = train(COMET_SIZES, X_comet, y_comet, "step", 5, np.random.default_rng(5))
X_test, y_test = comets(20000, np.random.default_rng(99))
correct = np.mean((forward(comet_params, X_test, "step")[-1][:, 0] > 0.5) == (y_test > 0.5))
print(f"[comet result] cost {comet_cost:.5f} on the {N_COMETS} comets; {100 * correct:.1f}% of 20000 new comets right")
fig, ax = plt.subplots(figsize=(7.2, 5.4))
draw_comets(ax)
rr, vv = np.meshgrid(np.linspace(0.45, 3.05, 300), np.linspace(-0.05, 2.25, 300))
pp = forward(comet_params, np.column_stack([rr.ravel(), vv.ravel()]), "step")[-1][:, 0].reshape(rr.shape)
ax.contour(rr, vv, pp, levels=[0.5], colors=[INK], linewidths=3.0)
r_line = np.linspace(0.45, 3.05, 200)
ax.plot(r_line, np.sqrt(2.0 / r_line), color=V[3], ls="--", lw=2.6)
ax.plot([], [], color=INK, lw=3.0, label=r"network, $p = 1/2$")
ax.plot([], [], color=V[3], ls="--", lw=2.6, label=r"$v = \sqrt{2/r}$")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=16,
          handletextpad=0.4, columnspacing=1.5)
save(fig, "comet_result")

# ============================ the derivative of a small program, three ways
X1, X2 = 2.0, 3.0
def program(x1, x2):
    return x1 * x2 + math.sin(x1)
exact_1 = X2 + math.cos(X1); exact_2 = X1

class Dual:
    """A value together with its derivative with respect to one input."""
    def __init__(self, value, slope): self.value, self.slope = value, slope
    def __add__(self, other): return Dual(self.value + other.value, self.slope + other.slope)
    def __mul__(self, other):
        return Dual(self.value * other.value, self.slope * other.value + self.value * other.slope)
def dual_sin(u): return Dual(math.sin(u.value), math.cos(u.value) * u.slope)

x1, x2 = Dual(X1, 1.0), Dual(X2, 0.0)          # derivative with respect to x1
v1 = x1 * x2; v2 = dual_sin(x1); y = v1 + v2
print(f"[forward mode] v1 = {v1.value:.4f} ({v1.slope:.4f}), v2 = {v2.value:.4f} ({v2.slope:.4f}), "
      f"y = {y.value:.4f} ({y.slope:.4f}); exact slope {exact_1:.4f}")
forward_error = abs(y.slope - exact_1)

# Reverse mode by hand: forward pass keeps v1, v2; backward pass from y.
v1_value = X1 * X2; v2_value = math.sin(X1); y_value = v1_value + v2_value
y_bar = 1.0; v1_bar = y_bar; v2_bar = y_bar
x1_bar = X2 * v1_bar + math.cos(X1) * v2_bar; x2_bar = X1 * v1_bar
print(f"[reverse mode] dy/dx1 = {X2 * v1_bar:.4f} + ({math.cos(X1) * v2_bar:.4f}) = {x1_bar:.4f}, "
      f"dy/dx2 = {x2_bar:.4f}; exact {exact_1:.4f}, {exact_2:.4f}")
reverse_error = abs(x1_bar - exact_1)
print(f"[errors] forward mode {forward_error:.1e}, reverse mode {reverse_error:.1e}")

def graph(ax, backward):
    place = {"x1": (0.0, 1.0), "x2": (0.0, -1.0), "sin": (2.4, 1.0), "mul": (2.4, -1.0),
             "add": (4.8, 0.0), "y": (7.0, 0.0)}
    node(ax, place["x1"], r"$x_1$"); node(ax, place["x2"], r"$x_2$")
    node(ax, place["sin"], r"$\sin$", radius=0.42, face="#E6ECF2", size=17)
    node(ax, place["mul"], r"$\times$", radius=0.42, face="#E6ECF2")
    node(ax, place["add"], r"$+$", radius=0.42, face="#E6ECF2")
    node(ax, place["y"], r"$y$")
    edges = [("x1", "sin"), ("x1", "mul"), ("x2", "mul"), ("sin", "add"), ("mul", "add"), ("add", "y")]
    for a, b in edges:
        if backward:
            arrow(ax, place[b], place[a], color=ACCENT, width=2.0, shrink=24)
        else:
            arrow(ax, place[a], place[b], shrink=24)
    def label(x, y, text, color=INK, size=17):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color)
    if not backward:
        label(0.0, 1.62, rf"${X1:g}$"); label(0.0, -1.62, rf"${X2:g}$")
        label(3.75, 0.98, rf"$v_2 = {v2_value:.3f}$"); label(3.65, -0.98, rf"$v_1 = {v1_value:g}$")
        label(7.0, 0.62, rf"${y_value:.3f}$")
    else:
        # Every arrow carries the derivative of the one step it belongs to.
        label(1.3, 1.42, rf"$\cos x_1 = {math.cos(X1):.3f}$", ACCENT, 16)
        label(1.75, 0.12, rf"$x_2 = {X2:g}$", ACCENT, 16)
        label(1.2, -1.3, rf"$x_1 = {X1:g}$", ACCENT, 16)
        label(3.75, 0.82, r"$1$", ACCENT, 16); label(3.75, -0.82, r"$1$", ACCENT, 16)
        label(2.4, 1.68, r"$v_2$", INK, 16); label(2.4, -1.68, r"$v_1$", INK, 16)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-0.7, 7.7); ax.set_ylim(-2.0, 2.0)

fig, ax = plt.subplots(figsize=(9.0, 4.2)); graph(ax, backward=False); save(fig, "graph_forward")
fig, ax = plt.subplots(figsize=(9.0, 4.4)); graph(ax, backward=True); save(fig, "graph_reverse")

# Backpropagation picture: values go forward, sensitivities come back.
fig, ax = plt.subplots(figsize=(9.4, 4.4))
draw_network(ax, [2, 4, 4, 1], labels=[[r"$r$", r"$v$"], None, None, [r"$p$"]])
ax.annotate("", xy=(6.2, 2.2), xytext=(0.4, 2.2), arrowprops=dict(arrowstyle="-|>", color=V[1], lw=3))
ax.text(3.3, 2.5, "forward pass: the values", ha="center", fontsize=17, color=V[1])
ax.annotate("", xy=(0.4, -2.2), xytext=(6.2, -2.2), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=3))
ax.text(3.3, -2.9, "backward pass: the sensitivities", ha="center", fontsize=17, color=ACCENT)
ax.text(7.25, 0.0, r"$\to C$", va="center", fontsize=21)
ax.set_xlim(-0.8, 8.3); ax.set_ylim(-3.3, 3.0)
save(fig, "backprop")

# Finite differences against the exact slope, and the cost of a full gradient.
hs = 10.0 ** np.arange(-15.0, -0.5, 0.5)
difference_error = np.array([abs((program(X1 + h, X2) - program(X1, X2)) / h - exact_1) for h in hs])
best = np.argmin(difference_error)
print(f"[finite difference] smallest error {difference_error[best]:.1e} at h = {hs[best]:.0e}; "
      f"error {difference_error[np.argmin(abs(hs - 1e-3))]:.1e} at h = 1e-3 and "
      f"{difference_error[np.argmin(abs(hs - 1e-13))]:.1e} at h = 1e-13")

widths = [4, 8, 16, 32, 64, 128, 256]
counts, ratios = [], []
for width in widths:
    sizes = [2, width, width, 1]
    params = new_network(sizes, rng)
    def clock(function, repeat):
        start = time.perf_counter()
        for _ in range(repeat): function()
        return (time.perf_counter() - start) / repeat
    repeat = 200 if width <= 64 else 40
    t_cost = min(clock(lambda: cost(params, X_comet, y_comet, "step"), repeat) for _ in range(5))
    t_gradient = min(clock(lambda: cost_and_gradient(params, X_comet, y_comet, "step"), repeat) for _ in range(5))
    counts.append(n_parameters(sizes)); ratios.append(t_gradient / t_cost)
    print(f"[gradient cost] {counts[-1]:6d} weights: reverse mode costs {ratios[-1]:.1f} evaluations of the cost, "
          f"finite differences {counts[-1] + 1}")
counts = np.array(counts)

fig, (left, right) = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"wspace": 0.38})
left.loglog(hs, difference_error, "o-", ms=5, color=V[1], label="finite difference")
left.axhline(1.1e-16, color=ACCENT, ls="--", label="automatic differentiation")
left.set_xlabel(r"step $h$"); left.set_ylabel("error of the derivative")
left.set_ylim(3e-17, 1); left.legend(frameon=False, fontsize=15, loc="upper center")
right.loglog(counts, counts + 1, "o-", ms=5, color=V[1], label="finite differences")
right.loglog(counts, ratios, "o-", ms=5, color=ACCENT, label="reverse mode")
right.set_xlabel("number of weights"); right.set_ylabel("evaluations of the cost")
right.legend(frameon=False, fontsize=15, loc="upper left")
save(fig, "derivative_check")
