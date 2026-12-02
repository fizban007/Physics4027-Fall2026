#!/usr/bin/env python3
"""Trains the physics-informed networks of Lecture 27 and writes
results/pinn.npz, which make_figures.py reads. Needs PyTorch; the figures
themselves need only numpy and matplotlib.

The system is a damped oscillator, u'' + 2 gamma u' + omega0^2 u = 0, with
u(0) = 1 and u'(0) = 0."""
import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
GAMMA, OMEGA0 = 0.3, 3.0
T_END = 6.0
N_POINTS = 200            # points at which the equation is enforced
HIDDEN = 32
SNAPSHOT_STEPS = [0, 300, 3000, 30000]
N_STEPS = 30000
RATE = 1.0e-3

def exact(t, gamma=GAMMA, omega0=OMEGA0):
    omega = math.sqrt(omega0 ** 2 - gamma ** 2)
    return np.exp(-gamma * t) * (np.cos(omega * t) + gamma / omega * np.sin(omega * t))

def network(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(1, HIDDEN), torch.nn.Tanh(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.Tanh(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.Tanh(),
        torch.nn.Linear(HIDDEN, 1))

def derivatives(net, t):
    """u, du/dt and d2u/dt2 of the network at the times t, by automatic
    differentiation with respect to the input."""
    u = net(t)
    du = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, t, torch.ones_like(du), create_graph=True)[0]
    return u, du, d2u

t_plot = np.linspace(0.0, T_END, 400)
t_plot_torch = torch.tensor(t_plot)[:, None]

# ---------------------------------------------------- the forward problem
net = network(0)
t_eq = torch.linspace(0.0, T_END, N_POINTS)[:, None].requires_grad_(True)
t_zero = torch.zeros(1, 1, requires_grad=True)
optimizer = torch.optim.Adam(net.parameters(), lr=RATE)
snapshots, loss_history = [], []
for step in range(N_STEPS + 1):
    if step in SNAPSHOT_STEPS:
        with torch.no_grad():
            snapshots.append(net(t_plot_torch)[:, 0].numpy().copy())
    optimizer.zero_grad()
    u, du, d2u = derivatives(net, t_eq)
    residual = d2u + 2.0 * GAMMA * du + OMEGA0 ** 2 * u
    u0, du0, _ = derivatives(net, t_zero)
    loss = (residual ** 2).mean() / OMEGA0 ** 4 + (u0 - 1.0).pow(2).sum() + du0.pow(2).sum()
    loss_history.append(loss.item())
    if step < N_STEPS:
        loss.backward()
        optimizer.step()
forward_error = np.max(np.abs(snapshots[-1] - exact(t_plot)))
print(f"[forward] loss {loss_history[0]:.3f} at the start, {loss_history[-1]:.2e} after {N_STEPS} steps; "
      f"largest error against the exact solution {forward_error:.4f}")
n_weights = sum(p.numel() for p in net.parameters())
print(f"[forward] network 1-{HIDDEN}-{HIDDEN}-{HIDDEN}-1 with {n_weights} weights, {N_POINTS} points")

# ------------------------------- few measurements, unknown coefficients
N_DATA = 12
NOISE = 0.03
T_DATA_END = 2.0
rng = np.random.default_rng(27)
t_data = np.sort(rng.uniform(0.0, T_DATA_END, N_DATA))
u_data = exact(t_data) + NOISE * rng.normal(size=N_DATA)
t_data_torch = torch.tensor(t_data)[:, None]
u_data_torch = torch.tensor(u_data)[:, None]

# A plain network: the loss is the misfit to the measurements only.
plain = network(1)
optimizer = torch.optim.Adam(plain.parameters(), lr=RATE)
for step in range(N_STEPS):
    optimizer.zero_grad()
    loss = ((plain(t_data_torch) - u_data_torch) ** 2).mean()
    loss.backward()
    optimizer.step()
with torch.no_grad():
    plain_curve = plain(t_plot_torch)[:, 0].numpy().copy()
print(f"[plain] misfit to the {N_DATA} measurements {math.sqrt(loss.item()):.4f}; "
      f"largest error over [0, {T_END:g}] {np.max(np.abs(plain_curve - exact(t_plot))):.3f}")

# The same network with the equation in the loss. The two coefficients of the
# equation are not known; they are trained along with the weights.
informed = network(1)
gamma_fit = torch.nn.Parameter(torch.tensor(0.0))
omega0_fit = torch.nn.Parameter(torch.tensor(1.0))
optimizer = torch.optim.Adam(list(informed.parameters()) + [gamma_fit, omega0_fit], lr=RATE)
coefficient_history = []
for step in range(N_STEPS):
    optimizer.zero_grad()
    u, du, d2u = derivatives(informed, t_eq)
    residual = d2u + 2.0 * gamma_fit * du + omega0_fit ** 2 * u
    misfit = ((informed(t_data_torch) - u_data_torch) ** 2).mean()
    loss = misfit + (residual ** 2).mean() / OMEGA0 ** 4
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        coefficient_history.append((step, gamma_fit.item(), omega0_fit.item()))
with torch.no_grad():
    informed_curve = informed(t_plot_torch)[:, 0].numpy().copy()
print(f"[informed] gamma = {gamma_fit.item():.3f} (true {GAMMA}), omega0 = {omega0_fit.item():.3f} (true {OMEGA0}); "
      f"largest error over [0, {T_END:g}] {np.max(np.abs(informed_curve - exact(t_plot))):.3f}")

np.savez("results/pinn.npz", t=t_plot, exact=exact(t_plot), snapshots=np.array(snapshots),
         snapshot_steps=np.array(SNAPSHOT_STEPS), loss_history=np.array(loss_history),
         t_data=t_data, u_data=u_data, plain=plain_curve, informed=informed_curve,
         coefficient_history=np.array(coefficient_history), gamma=GAMMA, omega0=OMEGA0,
         t_data_end=T_DATA_END, n_weights=n_weights, n_points=N_POINTS, noise=NOISE)
