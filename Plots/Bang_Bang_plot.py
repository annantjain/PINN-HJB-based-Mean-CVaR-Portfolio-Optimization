import torch
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PARAMETERS
# =========================
T = 1.0
W0 = 1.0
mu = 0.11
r = 0.01
sigma = 0.20

# =========================
# MODEL
# =========================
class PhiNet(torch.nn.Module):
    def __init__(self, hidden=1024, nlayers=2):
        super().__init__()
        dims = [3] + [hidden] * nlayers + [1]
        layers = []
        for i in range(len(dims)-2):
            layers.append(torch.nn.Linear(dims[i], dims[i+1]))
            layers.append(torch.nn.Softplus())
        layers.append(torch.nn.Linear(dims[-2], dims[-1]))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, t, w, y):
        t_in = (t / T).unsqueeze(-1)
        w_in = ((w - 0.01) / (5.0 - 0.01)).unsqueeze(-1)
        y_in = (y / (1.0 + torch.abs(y) + 1e-6)).expand_as(t_in)
        return self.net(torch.cat([t_in, w_in, y_in], dim=1)).squeeze(-1)

# =========================
# LOAD MODEL
# =========================
lam_val = 1.0
checkpoint = torch.load(f"Saved_PINN_Models/model_lambda_{lam_val:.2f}.pt",
                        map_location=device)

model = PhiNet().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

y_opt = checkpoint["y_opt"]

Nt = 200
dt = T / Nt

w = torch.tensor([W0], device=device)

traj_w = []
traj_pi = []
traj_phi = []
traj_t = []

for n in range(Nt):

    t = torch.tensor([n*dt], device=device)
    w_req = w.clone().detach().requires_grad_(True)

    V = model(t, w_req, torch.tensor([y_opt], device=device))

    V_w = torch.autograd.grad(V, w_req,
                             grad_outputs=torch.ones_like(V),
                             create_graph=True)[0]

    V_ww = torch.autograd.grad(V_w, w_req,
                              grad_outputs=torch.ones_like(V_w))[0]

    # optimal control
    mu_bar = mu - r
    pi = - (mu_bar * V_w) / (w_req * sigma**2 * V_ww + 1e-6)

    # switching function (FOC residual)
    Phi = (mu_bar * w_req * V_w
           + w_req**2 * sigma**2 * pi * V_ww)

    # store
    traj_w.append(w.item())
    traj_pi.append(pi.item())
    traj_phi.append(Phi.item())
    traj_t.append(n*dt)

    # simulate forward
    dW = torch.randn(1, device=device) * np.sqrt(dt)
    w = w * torch.exp(
        (r + pi*(mu-r) - 0.5*(pi*sigma)**2)*dt
        + pi*sigma*dW
    )

# =========================
# PLOT (DUAL AXIS)
# =========================
fig, ax1 = plt.subplots(figsize=(9,6))

# Control
ax1.plot(traj_t, traj_pi, label="Optimal Control π*(t)")
ax1.set_xlabel("Time t")
ax1.set_ylabel("π*(t)")
ax1.grid(True)

# Switching function
ax2 = ax1.twinx()
ax2.plot(traj_t, traj_phi, linestyle="--",
         label="Switching Function Φ(t)")
ax2.set_ylabel("Φ(t)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2)

plt.title(f"Control & Hamiltonian Optimality (λ={lam_val})")
plt.show()