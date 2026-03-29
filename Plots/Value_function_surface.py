import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PARAMETERS
# =========================
T = 1.0
W0 = 1.0
w_min, w_max = 0.01, 5.0
alpha = 0.95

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
        w_in = ((w - w_min) / (w_max - w_min)).unsqueeze(-1)
        y_in = (y / (1.0 + torch.abs(y) + 1e-6)).expand_as(t_in)
        inp = torch.cat([t_in, w_in, y_in], dim=1)
        return self.net(inp).squeeze(-1)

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
print(f"Loaded λ={lam_val}, y*={y_opt}")

# =========================
# GLOBAL GRID
# =========================
w_grid = np.linspace(0.05, 5.0, 400)
w_tensor = torch.tensor(w_grid, dtype=torch.float32, device=device)

y_tensor = torch.tensor(float(y_opt), dtype=torch.float32, device=device)

times = [0.0, 0.25*T, 0.5*T, 0.75*T, T]

# ============================================================
# ORIGINAL TIME SLICES
# ============================================================
plt.figure(figsize=(8,6))

for t_val in times:
    t_tensor = torch.ones_like(w_tensor) * t_val

    with torch.no_grad():
        V_pred = model(t_tensor, w_tensor, y_tensor).cpu().numpy()

    plt.plot(w_grid, V_pred, label=f"t={t_val:.2f}")

plt.xlabel("Wealth w")
plt.ylabel("V(t,w)")
plt.title(f"Time Evolution (Global) λ={lam_val}")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# ZOOMED PLOT 
# ============================================================
w_zoom = np.linspace(0.7, 1.3, 400) 
wz_tensor = torch.tensor(w_zoom, dtype=torch.float32, device=device)

plt.figure(figsize=(8,6))

for t_val in times:
    t_tensor = torch.ones_like(wz_tensor) * t_val

    with torch.no_grad():
        V_pred = model(t_tensor, wz_tensor, y_tensor).cpu().numpy()

    plt.plot(w_zoom, V_pred, label=f"t={t_val:.2f}")

plt.xlabel("Wealth w (zoom near kink)")
plt.ylabel("V(t,w)")
plt.title("Zoomed View: Smoothing of Hinge")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# GRADIENT PLOT 
# ============================================================
plt.figure(figsize=(8,6))

for t_val in times:
    w_req = wz_tensor.clone().detach().requires_grad_(True)
    t_tensor = torch.ones_like(w_req) * t_val

    V = model(t_tensor, w_req, y_tensor)

    V_w = torch.autograd.grad(
        V, w_req,
        grad_outputs=torch.ones_like(V),
        create_graph=False
    )[0]

    plt.plot(w_zoom, V_w.detach().cpu().numpy(),
             label=f"t={t_val:.2f}")

plt.xlabel("Wealth w")
plt.ylabel("V_w (slope)")
plt.title("Gradient Smoothing (kink disappears backward in time)")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# SECOND DERIVATIVE (CURVATURE)
# ============================================================
plt.figure(figsize=(8,6))

for t_val in times:

    w_req = wz_tensor.clone().detach().requires_grad_(True)
    t_tensor = torch.ones_like(w_req) * t_val

    V = model(t_tensor, w_req, y_tensor)

    V_w = torch.autograd.grad(
        V, w_req,
        grad_outputs=torch.ones_like(V),
        create_graph=True
    )[0]

    V_ww = torch.autograd.grad(
        V_w, w_req,
        grad_outputs=torch.ones_like(V_w)
    )[0]

    plt.plot(w_zoom, V_ww.detach().cpu().numpy(),
             label=f"t={t_val:.2f}")

plt.xlabel("Wealth w")
plt.ylabel("V_ww")
plt.title("Curvature Explosion at Terminal → Smooth Earlier")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# 3D SURFACE 
# ============================================================
t_grid = np.linspace(0.0, T, 80)
W, Tm = np.meshgrid(w_zoom, t_grid)

V_surface = np.zeros_like(W)

for i, t_val in enumerate(t_grid):
    t_tensor = torch.ones_like(wz_tensor) * t_val

    with torch.no_grad():
        V_pred = model(t_tensor, wz_tensor, y_tensor).cpu().numpy()

    V_surface[i, :] = V_pred

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(Tm, W, V_surface)

ax.set_xlabel("Time t")
ax.set_ylabel("Wealth w (zoomed)")
ax.set_zlabel("V(t,w)")
ax.set_title("Zoomed Value Function Surface")

plt.show()