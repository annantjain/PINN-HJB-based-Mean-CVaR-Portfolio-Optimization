import numpy as np
import matplotlib.pyplot as plt
import glob
from scipy.stats import norm
import time

T = 1.0              
r = 0.01              
mu = 0.11             
sigma = 0.20        
lam = 1.0            
alpha = 0.95         

W0 = 1.0
w_min, w_max = 0.01, 5.0   
Nw = 800                
Nt = 200                  
w_grid = np.linspace(w_min, w_max, Nw)
dw = w_grid[1] - w_grid[0]
dt = T / Nt
time_grid = np.linspace(0, T, Nt+1)

gamma = 1e-2         
eps_soft = 50.0      
eta_par = 1e-6      

max_policy_iters = 80
policy_tol = 1e-5
outer_iters = 20
outer_lr = 0.08     
clip_pi = 5.0  

def simulate_with_feedback(policy, n_sims, Nt_sim=None, seed=None):
    """
    Monte Carlo simulation of the wealth SDE under a feedback policy.
    - policy: array shape (Nt+1, Nw) mapping time index -> spatial policy slice
    - n_sims: number of Monte Carlo paths
    - Nt_sim: number of time steps to simulate. If None, uses global Nt (same as PDE grid).
    Returns: WT (array shape (n_sims,)) terminal wealths
    """
    if seed is not None:
        np.random.seed(seed)
    if Nt_sim is None:
        Nt_sim = Nt
    dt_sim = T / Nt_sim
    
    if Nt_sim != Nt:
        pass
    w = np.ones(n_sims) * W0

    for n in range(Nt_sim):
        time_idx = int(round(n * (Nt / float(Nt_sim))))
        time_idx = min(time_idx, Nt)   
        pi_slice = policy[time_idx, :]   

        pi_vec = np.interp(w, w_grid, pi_slice)   

        dW = np.sqrt(dt_sim) * np.random.randn(n_sims)
        drift = w * (r + pi_vec * (mu - r))
        diffusion = w * pi_vec * sigma
        w = w + drift * dt_sim + diffusion * dW
        w = np.maximum(w, 1e-12)
    return w

def empirical_mean_and_CVaR_logreturn(WT, alpha=0.95):
    """
    WT: terminal wealth array
    returns: mean_log_return_pct, CVaR_loss_pct
    - mean_log_return_pct = 100 * mean( log(WT / W0) )
    - CVaR_loss_pct = 100 * CVaR_alpha( -log(WT/W0) )
    """
    log_returns = np.log(WT / W0)     
    mean_log_return_pct = 100.0 * np.mean(log_returns)

    losses = -log_returns                 
    VaR = np.quantile(losses, alpha)
    tail_losses = losses[losses >= VaR]
    if len(tail_losses) == 0:
        CVaR = VaR
    else:
        CVaR = np.mean(tail_losses)
    CVaR_loss_pct = 100.0 * CVaR
    return mean_log_return_pct, CVaR_loss_pct

def compute_frontier_for_lambdas(lambda_list, y0=0.0, mc_sims=50000, mc_steps=None, verbose=True):
    """
    For each lambda value in lambda_list:
      - set global lam
      - solve bilevel (outer_optimization) to get policy
      - simulate mc_sims trajectories under policy
      - compute mean_log_return_pct and CVaR_loss_pct
    Returns lists of means and cvars aligned with lambda_list.
    """
    results = []
    for lam_val in lambda_list:
        print("\n--- lambda =", lam_val, " ---")
        global lam
        lam = lam_val

        # __NOTE: Make sure to generate policy files before running this script ______________________________________

        policy_opt = np.load(f"Saved_policies_HJB_DP\policy_lambda_drift(0.11){lam_val:.2f}.npy")

        # ______________________________________________________________
        t0 = time.time()
        WT = simulate_with_feedback(policy_opt, n_sims=mc_sims, Nt_sim=mc_steps, seed=123)
        t1 = time.time()
        print(f" MC {mc_sims} sims done in {t1-t0:.1f}s")

        mean_pct, CVaR_pct = empirical_mean_and_CVaR_logreturn(WT, alpha=alpha)
        print(f" mean_log_return (%) = {mean_pct:.4f}, CVaR (loss %) = {CVaR_pct:.4f}")

        results.append({
            'lambda': lam_val, 'mean_pct': mean_pct, 'CVaR_pct': CVaR_pct,
            'policy': policy_opt, 'WT': WT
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
        m = (r + pi*(mu-r) - 0.5*(pi*sigma)**2) * T
        s = (pi*sigma) * np.sqrt(T)
        mean_pct = 100.0 * m
        z_alpha = norm.ppf(alpha)
        cvar_loss = -m + (s * norm.pdf(z_alpha)) / (1-alpha)
        cvar_pct = 100.0 * cvar_loss
        means.append(mean_pct)
        cvars.append(cvar_pct)
    return np.array(means), np.array(cvars), pi_range


# ---------------------------------------------------
# Load Dynamic HJB-PINN results from saved npz files
# ---------------------------------------------------
#Generate list of all saved PINN results (make sure to run the training script first to generate these files or use saved PINN models to generate npz files with the same naming convention) ______________________________________
pinn_files = sorted(glob.glob("file_name_hjb_pinn_*.npz"))

means_pinn = []
cvars_pinn = []
lambda_pinn = []


for f in pinn_files:
    data = np.load(f)
    lambda_pinn.append(float(data["lambda_val"]))
    means_pinn.append(float(data["mean_pct"]))
    cvars_pinn.append(float(data["CVaR_pct"]))

# ---------------------------------------------------
# Compute Dynamic HJB-DP results (directly from code)
# ---------------------------------------------------
lambda_list = [0.00,0.05, 0.10,0.25, 0.50, 0.75, 1.00]
mc_sims = 50000
mc_steps = Nt  

results_hjb = compute_frontier_for_lambdas(lambda_list, y0=0.0, mc_sims=mc_sims, mc_steps=mc_steps)

means_hjb = [r['mean_pct'] for r in results_hjb]
cvars_hjb = [r['CVaR_pct'] for r in results_hjb]
lambda_hjb = [r['lambda'] for r in results_hjb]

# ---------------------------------------------------
# Static (Buy-and-Hold) Frontier
# ---------------------------------------------------
means_static, cvars_static, pi_range = static_frontier(mu, r, sigma, T, alpha=alpha)

# ---------------------------------------------------
# Combined Efficient Frontier Plot
# ---------------------------------------------------
plt.figure(figsize=(8,6))

# HJB-PINN (Dynamic)
plt.plot(means_pinn, cvars_pinn, marker='o', linewidth=2.5, color='royalblue', label="Dynamic (HJB-PINN)")

# HJB-DP (Dynamic)
plt.plot(means_hjb, cvars_hjb, marker='s', linewidth=2.5, color='darkorange', label="Dynamic (HJB-DP)")

# Static (Buy & Hold)
plt.plot(means_static, cvars_static, linestyle="--", linewidth=2, color='gray', label="Static (Buy & Hold)")

# Annotate λ values
for i, lam_val in enumerate(lambda_pinn):
    plt.text(means_pinn[i] + 0.05, cvars_pinn[i], f"λ={lam_val}", fontsize=9, color='royalblue')

for i, lam_val in enumerate(lambda_hjb):
    plt.text(means_hjb[i] + 0.05, cvars_hjb[i], f"λ={lam_val}", fontsize=9, color='darkorange')

plt.xlabel("Expected log-return [%]", fontsize=12)
plt.ylabel("CVaR of log-return (loss) [%]", fontsize=12)
plt.title("Efficient Frontier: pinn-NN vs HJB-DP vs Static", fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)

xmin, xmax = plt.xlim()
plt.xticks(np.arange(np.floor(xmin), np.ceil(xmax)+1, 2))

plt.tight_layout()
plt.show()
