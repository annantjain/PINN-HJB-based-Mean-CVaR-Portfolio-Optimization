import torch
import numpy as np
import matplotlib.pyplot as plt

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PARAMETERS
# =========================
T = 1.0
W0 = 1.0
mu = 0.11
r = 0.01
sigma = 0.20

Nt = 200
dt = T / Nt

# =========================
# MODEL (same as training)
# =========================
class PhiNet(torch.nn.Module):
    def __init__(self, hidden=1024, nlayers=2):
        super().__init__()
        dims = [3] + [hidden]*nlayers + [1]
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
        inp = torch.cat([t_in, w_in, y_in], dim=1)
        return self.net(inp).squeeze(-1)

# =========================
# LOAD MODEL
# =========================
lam_val = 1.0
delta = 50  
checkpoint = torch.load(f"Saved_PINN_Models/model_lambda_{lam_val:.2f}.pt",
                        map_location=device)

model = PhiNet().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

y_opt = checkpoint["y_opt"]
print(f"Loaded λ={lam_val}, y*={y_opt}")

# =========================
# POLICY FROM VALUE FUNCTION
# =========================
def compute_pi(model, t, w, y):

    w_req = w.clone().detach().requires_grad_(True)

    V = model(t, w_req, y)

    V_w = torch.autograd.grad(
        V, w_req,
        grad_outputs=torch.ones_like(V),
        create_graph=True
    )[0]

    V_ww = torch.autograd.grad(
        V_w, w_req,
        grad_outputs=torch.ones_like(V_w)
    )[0]

    mu_bar = mu - r

    V_ww = torch.clamp(V_ww, min=1e-3)
    denom = w_req * sigma**2 * V_ww

    pi = - (mu_bar * V_w) / (denom + 1e-3)
    pi = torch.clamp(pi, -10.0, 10.0)

    return pi.detach()

# =========================
# SIMULATE TRAJECTORIES
# =========================
def simulate_paths(y_val, n_paths=50, Nt=200):

    dt = T / Nt
    w = np.ones(n_paths, dtype=np.float32) * W0

    paths = np.zeros((n_paths, Nt+1), dtype=np.float32)
    paths[:, 0] = w

    for n in range(Nt):

        t = n * dt

        for i in range(n_paths):

            w_tensor = torch.tensor([w[i]], dtype=torch.float32, device=device)
            t_tensor = torch.tensor([t], dtype=torch.float32, device=device)
            y_tensor = torch.tensor(float(y_val), dtype=torch.float32, device=device)

            pi = compute_pi(model, t_tensor, w_tensor, y_tensor).item()

            dW = np.sqrt(dt) * np.random.randn()

            w[i] = w[i] * np.exp(
                (r + pi*(mu-r) - 0.5*(pi*sigma)**2)*dt
                + pi*sigma*dW
            )

        paths[:, n+1] = w

    return paths

# =========================
# GENERATE PATHS
# =========================


y_low  = y_opt - delta
y_mid  = y_opt
y_high = y_opt + delta

paths_low  = simulate_paths(y_low)
paths_mid  = simulate_paths(y_mid)
paths_high = simulate_paths(y_high)

time = np.linspace(0, T, Nt+1)

# =========================
# SUBPLOTS 
# =========================
fig, axes = plt.subplots(1, 3, figsize=(18,5), sharey=True)


for p in paths_low:
    axes[0].plot(time, p, alpha=0.5)
axes[0].set_title("Conservative (y* - Δ)")
axes[0].set_xlabel("Time")
axes[0].grid(True)

# --- Optimal ---
for p in paths_mid:
    axes[1].plot(time, p, alpha=0.5)
axes[1].set_title("Optimal (y*)")
axes[1].set_xlabel("Time")
axes[1].grid(True)


for p in paths_high:
    axes[2].plot(time, p, alpha=0.5)
axes[2].set_title("Aggressive (y* + Δ)")
axes[2].set_xlabel("Time")
axes[2].grid(True)


for ax in axes:
    ax.set_ylabel("Wealth")
    ax.tick_params(labelleft=True)

plt.tight_layout()
plt.show()