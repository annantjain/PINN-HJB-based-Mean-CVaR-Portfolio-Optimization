import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange
import matplotlib.pyplot as plt
import copy
import wandb
from scipy.stats import norm
# =========================
# WANDB INIT (OFFLINE MODE)
# =========================
wandb.init(
    project="PINN-CVaR-Optimization_lam_1.0_0.001_0.01_300_20",
    mode="offline",  
    name="run_seed_1",
    config={}
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)
T = 1.0
r = 0.01
mu = 0.11
sigma = 0.20

lam = 0.0
alpha = 0.95

W0 = 1.0
w_min, w_max = 0.01, 5.0
Nw_grid = 800 

Nt_sim = 200
dt = T / Nt_sim
time_grid = np.linspace(0.0, T, Nt_sim + 1)

eps_soft = 20.0   
gamma_reg = 1e-3   

inner_epochs = 500    
batch_size = 512       
lr_phi = 5e-4

outer_iters = 15
outer_lr = 0.1          
k_updates=5

lambda1=0.0

seed = 1
np.random.seed(seed)
torch.manual_seed(seed)

def softplus_np(z, k=eps_soft):
    return (1.0 / k) * np.log1p(np.exp(k * z))

def softplus_torch(z, k=eps_soft):
    return (1.0 / k) * torch.log1p(torch.exp(k * z))

def d_softplus_torch(z, k=eps_soft):
    return torch.sigmoid(k * z) 

def terminal_f_torch(w, y):
    x = -torch.log(torch.clamp(w / W0, min=1e-12))
    hinge = softplus_torch(x - y)  
    return x + lam * (y + (1.0 / (1.0 - alpha)) * hinge)

def terminal_df_dy_torch(w, y):
    x = -torch.log(torch.clamp(w / W0, min=1e-12))
    return lam * (1.0 - (1.0 / (1.0 - alpha)) * d_softplus_torch(x - y))
    
class PhiNet(nn.Module):
    def __init__(self, hidden=1024, nlayers=2):
        super().__init__()
        dims = [3] + [hidden] * nlayers + [1]
        layers = []
        for i in range(len(dims)-2):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.Softplus())
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, t, w, y_scalar):
        t_in = (t / T).unsqueeze(-1)        
        w_in = ((w - w_min) / (w_max - w_min)).unsqueeze(-1) 
        y_scalar = y_scalar.to(device)
        y_in = (y_scalar / (1.0 + torch.abs(y_scalar) + 1e-6)).expand_as(t_in)
        inp = torch.cat([t_in, w_in, y_in], dim=1) 
        out = self.net(inp).squeeze(-1)            
        return out


def compute_policy_from_phi(
    phi_net,
    t_tensor,
    w_tensor,
    y_scalar,
    eps=gamma_reg,
    clip_val=5.0,
    require_grad=True
):

    t = t_tensor.to(device).float()
    w = w_tensor.to(device).float()
    y = y_scalar

    # =========================================================
    # CASE 1: TRAINING / LOSS (gradients ENABLED)
    # =========================================================
    mu_bar = mu - r
    if require_grad:

        # we need ∂Φ/∂w
        w_req = w.clone().detach().requires_grad_(True)

        Phi = phi_net(t, w_req, y)

        Phi_w = torch.autograd.grad(
            Phi,
            w_req,
            grad_outputs=torch.ones_like(Phi),
            create_graph=True,
            retain_graph=True
        )[0]
        Phi_ww = torch.autograd.grad(Phi_w, w_req,
                                     grad_outputs=torch.ones_like(Phi_w),
                                     create_graph=False,
                                     retain_graph=False)[0]
        
        Phi_ww_safe = torch.clamp(Phi_ww, min=5e-2) 
        denom = w_req * sigma**2 * Phi_ww_safe
        denom = torch.clamp(denom, min=1e-3, max=50)
        pi =  - (mu_bar  * (Phi_w / (denom+1e-3)))
        pi = torch.clamp(pi, -5.0, 5.0)
        return pi, Phi, Phi_w, None

    # =========================================================
    # CASE 2: SIMULATION (NO GRADIENTS)
    # =========================================================
    else:
        w_req = w.clone().detach().requires_grad_(True)
        phi = phi_net(t, w_req, y)

        Phi_w = torch.autograd.grad(phi, w_req,
                                     grad_outputs=torch.ones_like(phi),
                                     create_graph=True,
                                     retain_graph=True)[0]
        
        Phi_ww = torch.autograd.grad(Phi_w, w_req,
                                     grad_outputs=torch.ones_like(Phi_w),
                                     create_graph=False,
                                     retain_graph=False)[0]
        Phi_ww_safe = torch.clamp(Phi_ww, min=5e-2) 
        denom = w_req * sigma**2 * Phi_ww_safe
        denom = torch.clamp(denom, min=1e-3, max=50)
        pi =  - (mu_bar  * (Phi_w / (denom+1e-3)))

        pi = torch.clamp(pi, -5.0, 5.0)

        return pi.detach(), phi.detach(), Phi_w.detach(), None

def simulate_trajectories(phi_net, y_scalar, batch_size, Nt, dt, device=device):

    batch = batch_size
    w0 = torch.ones(batch, device=device) * W0

    traj_w = torch.zeros(batch, Nt + 1, device=device)
    traj_t = torch.zeros(batch, Nt + 1, device=device)
    traj_pi = torch.zeros(batch, Nt + 1, device=device)

    traj_w[:, 0] = w0
    traj_t[:, 0] = 0.0

    sqrt_dt = torch.sqrt(torch.tensor(dt, device=device))
    traj_dW = sqrt_dt * torch.randn(batch, Nt, device=device)

    for n in range(Nt):
        t_n = torch.full((batch,), n * dt, device=device)
        w_n = traj_w[:, n]

        pi_n, _, _, _ = compute_policy_from_phi(
            phi_net, t_n, w_n, y_scalar,
            eps=gamma_reg, clip_val=5.0, require_grad= False
        )
        traj_pi[:, n] = pi_n
        expo = (
            (r + pi_n * (mu - r) - 0.5 * (pi_n * sigma)**2) * dt
            + pi_n * sigma * traj_dW[:, n]
        )

        expo = torch.clamp(expo, -10.0, 10.0)  
        w_next = w_n * torch.exp(expo)
        traj_w[:, n + 1] = torch.clamp(w_next, min=1e-8)
        traj_t[:, n + 1] = (n + 1) * dt

    # final policy 
    pi_T, _, _, _ = compute_policy_from_phi(
        phi_net,
        torch.full((batch,), T, device=device),
        traj_w[:, -1],
        y_scalar,
        require_grad=False
    )
    traj_pi[:, -1] = pi_T

    return traj_t, traj_w, traj_pi, traj_dW


def compute_loss_on_batch(
    phi_net,
    traj_t,
    traj_w,
    traj_pi,
    traj_dW,     
    y_scalar
):
    batch, steps = traj_w.shape
    dt = T / (steps - 1)

    # flatten
    t_flat  = traj_t.reshape(-1)
    w_flat  = traj_w.reshape(-1)
    pi_flat = traj_pi.reshape(-1).detach()

    # require gradients
    t_req = t_flat.clone().detach().requires_grad_(True)
    w_req = w_flat.clone().detach().requires_grad_(True)

    Phi = phi_net(t_req, w_req, y_scalar)

    # first derivatives
    Phi_t = torch.autograd.grad(
        Phi, t_req, grad_outputs=torch.ones_like(Phi),
        retain_graph=True, create_graph=True
    )[0]

    Phi_w = torch.autograd.grad(
        Phi, w_req, grad_outputs=torch.ones_like(Phi),
        retain_graph=True, create_graph=True
    )[0]

    Phi_ww = torch.autograd.grad(
        Phi_w, w_req, grad_outputs=torch.ones_like(Phi_w),
        retain_graph=True, create_graph=False
    )[0]

    mu_bar = mu - r
    Phi_ww_safe = torch.clamp(Phi_ww, min=1e-3) 
    denom = w_req * sigma**2 * Phi_ww_safe
    denom = torch.clamp(denom, min=1e-3)
    pi_star = - (mu_bar * Phi_w) / (denom + 1e-3)

    drift = w_req * (r + pi_star * mu_bar)
    diffusion = 0.5 * w_req**2 * pi_star**2 * sigma**2

    # ===== HJB loss =====
    H = drift * Phi_w + diffusion * Phi_ww
    hjb_loss = torch.mean((Phi_t + H) ** 2)

    # ===== BSDE loss =====
    Phi_mat = Phi.reshape(batch, steps)
    Phi_next = Phi_mat[:, 1:]
    Phi_curr = Phi_mat[:, :-1]

    Z = (
        traj_w[:, :-1]
        * traj_pi[:, :-1]
        * sigma
        * Phi_w.reshape(batch, steps)[:, :-1]
    )

    bsde_resid = (
        Phi_next
        - Phi_curr
        - H.reshape(batch, steps)[:, :-1] * dt
        + Z * traj_dW
    )
    bsde_loss = torch.mean(bsde_resid ** 2)

    # ===== Terminal losses =====
    Phi_T = Phi_mat[:, -1]
    w_T = traj_w[:, -1]

    x = -torch.log(torch.clamp(w_T / W0, min=1e-12))
    hinge = softplus_torch(x - y_scalar)
    G_T = x + lam * (y_scalar + hinge / (1 - alpha))

    term_loss = torch.mean((Phi_T - G_T) ** 2)

    # analytic terminal gradient 
    indicator = torch.sigmoid(eps_soft * (x - y_scalar))
    dG_dw = -(1.0 / w_T) * (1.0 + lam * indicator / (1 - alpha))

    Phi_w_T = Phi_w.reshape(batch, steps)[:, -1]
    term_grad_loss = torch.mean((Phi_w_T - dG_dw) ** 2)

    # ===== TOTAL LOSS =====
    loss = (
        lambda1 * bsde_loss
        + hjb_loss
        + term_loss
        + term_grad_loss
    )

    return (
        loss,
        term_loss.detach(),
        term_grad_loss.detach(),
        hjb_loss.detach(),
        bsde_loss.detach()
    )


def compute_validation_loss(phi_net, y_scalar, batch_size=512):

    phi_net.eval()


    traj_t, traj_w, traj_pi, traj_dW = simulate_trajectories(
        phi_net,
        y_scalar,
        batch_size,
        Nt_sim,
        dt,
        device=device
    )

    loss, _, _, _, _ = compute_loss_on_batch(
        phi_net,
        traj_t,
        traj_w,
        traj_pi,
        traj_dW,
        y_scalar
    )
    phi_net.train()

    return loss.item()

def train_inner_for_y(y_value, phi_net, inner_epochs=inner_epochs, batch_size=batch_size):

    phi_net.to(device)
    phi_net.train()

    optimizer = optim.Adam(phi_net.parameters(), lr=lr_phi)

    y_torch = torch.tensor(float(y_value), device=device, dtype=torch.float32)

    history = {
        "train_loss": [],
        "val_loss": [],
        "hjb": [],
        "term": [],
        "term_grad": [],
        "bsde": [],
    }

    for it in range(inner_epochs):

        # ===== TRAINING BATCH =====
        traj_t, traj_w, traj_pi, traj_dW = simulate_trajectories(
            phi_net, y_torch, batch_size, Nt_sim, dt, device=device
        )

        loss, term_l, term_gradl, hjb_l, bsde_l = compute_loss_on_batch(
            phi_net, traj_t, traj_w, traj_pi, traj_dW, y_torch
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(phi_net.parameters(), max_norm=2.0)
        optimizer.step()

        # ===== VALIDATION =====
        val_loss = compute_validation_loss(phi_net, y_torch, batch_size)

        wandb.log({
            "train_loss": loss.item(),
            "val_loss": val_loss,
            "hjb_loss": hjb_l.item(),
            "bsde_loss": bsde_l.item(),
            "term1_loss": term_l.item(),
            "term_grad_loss": term_gradl.item(),
            "iteration": it
        })
        # ===== STORE =====
        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss)
        history["hjb"].append(hjb_l.item())
        history["term"].append(term_l.item())
        history["term_grad"].append(term_gradl.item())
        history["bsde"].append(bsde_l.item())

        if (it % 20) == 0 or it == inner_epochs - 1:

            print(
                f"[inner] iter {it:04d} | "
                f"train={loss.item():.4e} | val={val_loss:.4e} | "
                f"hjb={hjb_l.item():.4e} | term={term_l.item():.4e} | "
                f"term_grad={term_gradl.item():.4e} | "
                f"bsde={bsde_l.item():.4e}"
            )

    return phi_net, history


def evaluate_V_and_grad_y(phi_net, y_value):
    phi_net.eval()
    y_torch = torch.tensor(float(y_value), device=device, dtype=torch.float32, requires_grad=True)
    t0 = torch.tensor(0.0, device=device)
    w0 = torch.tensor(float(W0), device=device)
    V = phi_net(t0.expand(1), w0.expand(1), y_torch).squeeze()
    dV_dy = torch.autograd.grad(V, y_torch)[0].item()
    return V.item(), dV_dy

def outer_loop_y(y0=0.0):
    phi_net = PhiNet().to(device).float()
    current_y = float(y0)
    outer_history = []
    full_history = {
        "train_loss": [],
        "val_loss": [],
        "hjb": [],
        "term": [],
        "term_grad": [],
        "bsde": [],
    }
    for k in range(outer_iters):
        print("\n" + "#" * 60)
        print(f"Outer iter {k+1}/{outer_iters}, current y = {current_y:.6f}")
        phi_net, hist = train_inner_for_y(current_y, phi_net, inner_epochs=inner_epochs, batch_size=batch_size)
        prev_y=current_y
        for key in full_history:
            full_history[key].extend(hist[key]) 
        for _ in range(k_updates):
            Vval, dV = evaluate_V_and_grad_y(phi_net, current_y)
            y_update = -outer_lr * dV / (1 + abs(dV))
            current_y += y_update

        print(f"--> After inner train: V(y) = {Vval:.6f}, dV/dy = {dV:.6f}")
        wandb.log({
            "outer_iter": k,
            "y": current_y,
            "V": Vval,
            "dV_dy": dV
        })
        outer_history.append((prev_y, Vval, dV))
        print(f"Update y: {prev_y:.6f} -> {current_y:.6f}")
        current_y = float(current_y)

    return current_y, phi_net, outer_history, full_history


def simulate_with_phi(phi_net, y_value, n_sims=50000, Nt_sim=200, seed=None):
    """
    Monte Carlo simulate terminal wealth WT using PINN neural policy.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    dt = T / Nt_sim
    w = np.ones(n_sims) * W0
    for n in range(Nt_sim):
        t_n = np.ones(n_sims) * (n * dt)
        w_tensor = torch.tensor(w, dtype=torch.float32, device=device)
        t_tensor = torch.tensor(t_n, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(float(y_value), dtype=torch.float32, device=device)
        
        pi_batch, _, _, _ = compute_policy_from_phi(phi_net, t_tensor, w_tensor, y_tensor, require_grad=False)

        pi_vec = pi_batch.detach().cpu().numpy()
        pi_vec = np.clip(pi_vec, -5.0, 5.0)

        dW = np.sqrt(dt) * np.random.randn(n_sims)
        w = w * np.exp(
            (r + pi_vec * (mu - r) - 0.5 * (pi_vec * sigma)**2) * dt
            + pi_vec * sigma * dW
        )
    return w


def empirical_mean_and_CVaR_logreturn(WT, alpha=0.95):
    log_returns = np.log(WT / W0)
    mean_log_return_pct = 100.0 * np.mean(log_returns)
    losses = -log_returns
    VaR = np.quantile(losses, alpha)
    tail_losses = losses[losses >= VaR]
    CVaR = np.mean(tail_losses) if len(tail_losses) > 0 else VaR
    return mean_log_return_pct, 100.0 * CVaR


def save_lambda_result(lam_val, mean_pct, CVaR_pct, filename=None):
    if filename is None:
        filename = f"PINN1_retry1_{lam_val:.2f}.npz"
    np.savez(filename, lambda_val=lam_val,
             mean_pct=mean_pct,
             CVaR_pct=CVaR_pct)
    print(f"Saved results for λ={lam_val} -> {filename}")

def save_model(phi_net, y_value, lam_val, path="saved_models"):
    import os
    os.makedirs(path, exist_ok=True)
    save_path = f"{path}/model_lambda_{lam_val:.2f}.pt"
    torch.save({
        "model_state_dict": phi_net.state_dict(),
        "y_opt": y_value,
        "lambda": lam_val
    }, save_path)
    print(f"Saved model for λ={lam_val} at {save_path}")

def compute_frontier_PINN(lambda_list, y0=0.0, mc_sims=50000, mc_steps=200):
    results = []
    for lam_val in lambda_list:
        global lam
        lam = lam_val
        print(f"\n--- λ={lam_val} ---")

        # Train for this lambda
        final_y, trained_phi, outer_hist, history = outer_loop_y(y0)

        save_model(trained_phi, final_y, lam_val)
        wandb.save(f"saved_models/model_lambda_{lam_val:.2f}.pt")
        print(f"\nPlotting losses for λ={lam_val}")
        plot_training(history, lam_val)

        WT = simulate_with_phi(trained_phi, final_y, n_sims=mc_sims, Nt_sim=mc_steps, seed=123)

        mean_pct, CVaR_pct = empirical_mean_and_CVaR_logreturn(WT, alpha=alpha)
        save_lambda_result(lam_val, mean_pct, CVaR_pct)
        print(f"Mean log-return={mean_pct:.4f}%, CVaR={CVaR_pct:.4f}%")

        results.append({
            'lambda': lam_val, 'y_opt': final_y,
            'mean_pct': mean_pct, 'CVaR_pct': CVaR_pct,
            'phi_net': trained_phi, 'WT': WT, 'history': outer_hist
        })
    return results

def static_frontier(mu, r, sigma, T, alpha=0.95, pi_range=np.linspace(-0.5, 2.5, 100)):
    """
    Compute mean log-return and CVaR for static (buy-and-hold) strategies.
    pi_range: array of constant fractions in risky asset
    Returns arrays of (means, cvars, pi_range)
    """
    means = []
    cvars = []
    for pi in pi_range:
        # distribution of log(W_T/W0) under constant pi
        m = (r + pi*(mu-r) - 0.5*(pi*sigma)**2) * T
        s = (pi*sigma) * np.sqrt(T)

        # expected log-return (%)
        mean_pct = 100.0 * m

        # CVaR of losses (%)
        z_alpha = norm.ppf(alpha)
        cvar_loss = -m + (s * norm.pdf(z_alpha)) / (1-alpha)
        cvar_pct = 100.0 * cvar_loss

        means.append(mean_pct)
        cvars.append(cvar_pct)

    return np.array(means), np.array(cvars), pi_range

def plot_training(history, lam_val):

    # ===== Train vs Validation =====
    plt.figure()
    plt.plot(history["train_loss"], label="Train")
    plt.plot(history["val_loss"], label="Validation")
    plt.yscale("log")
    plt.legend()
    fname1 = f"train_val_lambda_{lam_val}.png"
    plt.savefig(fname1)
    plt.close()

    wandb.log({
        f"train_val_lambda_{lam_val}": wandb.Image(fname1)
    })

    # ===== Loss Components =====
    plt.figure()
    plt.plot(history["hjb"], label="HJB")
    plt.plot(history["term"], label="Terminal")
    plt.plot(history["term_grad"], label="Terminal Grad")
    plt.plot(history["bsde"], label="BSDE")
    plt.yscale("log")
    plt.legend()
    fname2 = f"loss_components_lambda_{lam_val}.png"
    plt.savefig(fname2)
    plt.close()

    wandb.log({
        f"loss_components_lambda_{lam_val}": wandb.Image(fname2)
    })

if __name__ == "__main__":
    lambda_list = [0.0,0.05,0.1,0.25,0.50,0.75,1.00]
    mc_sims = 100000

    results = compute_frontier_PINN(lambda_list, y0=0.0, mc_sims=mc_sims, mc_steps=Nt_sim)

    means_dyn = [r['mean_pct'] for r in results]
    cvars_dyn = [r['CVaR_pct'] for r in results]
    lambda_val=[r['lambda'] for r in results]
    y_dyn = [r['y_opt'] for r in results]
    for i in range(len(lambda_val)):
        wandb.log({
            "lambda": lambda_val[i],
            "mean_return": means_dyn[i],
            "cvar": cvars_dyn[i],
            "optimal_y": y_dyn[i]
        })
    means_static, cvars_static, pi_range = static_frontier(mu, r, sigma, T, alpha=alpha)

    plt.figure(figsize=(7,5))
    plt.plot(means_dyn, cvars_dyn, marker='o', linewidth=2, label="Dynamic (PINN+HJB)")
    plt.plot(means_static, cvars_static, linestyle="--", linewidth=2, label="Static (constant pi)")
    for i, lam_val in enumerate(lambda_list):
        plt.text(means_dyn[i], cvars_dyn[i], f" λ={lam_val}", fontsize=9)
    plt.xlabel("Expected log-return [%]")
    plt.ylabel("CVaR of log-return (loss) [%]")
    plt.title("Efficient Frontier: PINN vs Static")
    plt.legend()
    plt.grid(True)

    xmin, xmax = plt.xlim()
    plt.xticks(np.arange(np.floor(xmin), np.ceil(xmax)+1, 2))
    plt.savefig("efficient_frontier.png")
    plt.close()
    wandb.log({
        "efficient_frontier": wandb.Image("efficient_frontier.png")
    })
    wandb.finish()

