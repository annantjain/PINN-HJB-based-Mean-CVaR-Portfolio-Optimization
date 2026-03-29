import torch
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== SAME PARAMETERS =====
T = 1.0
W0 = 1.0
alpha = 0.95

# ===== TRUE TERMINAL FUNCTION =====
def true_terminal_G(w, y, lam):
    x = -np.log(np.clip(w / W0, 1e-12, None))
    hinge = np.maximum(x - y, 0.0)
    return x + lam * (y + hinge / (1 - alpha))

# ===== LOAD MODEL CLASS =====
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
        inp = torch.cat([t_in, w_in, y_in], dim=1)
        return self.net(inp).squeeze(-1)

# ===== LAMBDAS =====
lambda_list = [0.0, 0.10, 0.50, 1.00]

# ===== GRID =====
w_grid = np.linspace(0.05, 5.0, 500)

plt.figure(figsize=(8,6))

for lam_val in lambda_list:

    checkpoint = torch.load(f"Saved_PINN_Models/model_lambda_{lam_val:.2f}.pt",
                            map_location=device)

    model = PhiNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_opt = checkpoint["y_opt"]

    # ===== PINN prediction =====
    w_tensor = torch.tensor(w_grid, dtype=torch.float32, device=device)
    t_tensor = torch.ones_like(w_tensor) * T
    y_tensor = torch.tensor(float(y_opt), device=device)

    with torch.no_grad():
        V_pred = model(t_tensor, w_tensor, y_tensor).cpu().numpy()

    # ===== TRUE FUNCTION =====
    G_true = true_terminal_G(w_grid, y_opt, lam_val)

    # ===== PLOT =====
    plt.plot(w_grid, V_pred, label=f"PINN λ={lam_val}")
    plt.plot(w_grid, G_true, linestyle='--', label=f"True λ={lam_val}")

plt.xlabel("Wealth $w$")
plt.ylabel("Value Function at $t=T$")
plt.title("Terminal Condition: PINN vs True Hinge")
plt.legend()
plt.grid(True)
plt.savefig("terminal_hinge_comparison.png")
plt.show()