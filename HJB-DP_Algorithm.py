import numpy as np
from scipy.interpolate import interp1d
from tqdm import trange
import matplotlib.pyplot as plt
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

def softplus(z, k=eps_soft):
    return (1.0 / k) * np.log1p(np.exp(k * z))

def d_softplus(z, k=eps_soft):
    return 1.0 / (1.0 + np.exp(-k * z)) 

def terminal_f(w_vals, y):
    x = -np.log(np.maximum(w_vals, 1e-12) / W0)
    hinge = softplus(x - y)          
    return x + lam * (y + (1.0/(1.0 - alpha)) * hinge)

def terminal_df_dy(w_vals, y):
    x = -np.log(np.maximum(w_vals, 1e-12) / W0)
    return lam * (1.0 - (1.0/(1.0 - alpha)) * d_softplus(x - y))

def build_operator_coeffs(pi_at_layer):
    N = Nw
    lower = np.zeros(N-1)
    diag = np.zeros(N)
    upper = np.zeros(N-1)
    mu_bar = mu - r

    a = w_grid * (r + pi_at_layer * mu_bar)   
    b = 0.5 * w_grid * w_grid * ( (pi_at_layer**2) * (sigma**2) + eta_par**2 ) 

    for i in range(1, N-1):
        ai = a[i]
        bi = b[i]
        if ai >= 0:
            lower[i-1] = - ai / dw + bi / (dw*dw)
            diag[i]     = ai / dw - 2.0 * bi / (dw*dw)
            upper[i]    = bi / (dw*dw)
        else:
            lower[i-1] = bi / (dw*dw)
            diag[i]     = - ai / dw - 2.0 * bi / (dw*dw)
            upper[i]    = ai / dw + bi / (dw*dw)

    i = 0
    ai = a[i]; bi = b[i]
    lower0 = 0.0
    if ai >= 0:
        diag[i] = ai / dw - 2.0 * bi / (dw*dw)
        if N>1:
            upper[0] = bi / (dw*dw)
    else:
        diag[i] = - ai / dw - 2.0 * bi / (dw*dw)
        if N>1:
            upper[0] = ai / dw + bi / (dw*dw)

    i = N-1
    ai = a[i]; bi = b[i]
    if ai >= 0:
        lower[-1] = - ai / dw + bi / (dw*dw)
        diag[i] = ai / dw - 2.0 * bi / (dw*dw)
    else:
        lower[-1] = bi / (dw*dw)
        diag[i] = - ai / dw - 2.0 * bi / (dw*dw)

    return lower, diag, upper


def solve_linear_backward_with_policy(u_terminal, policy):
    N = Nw
    u = np.zeros((Nt+1, N))
    u[-1,:] = u_terminal.copy()

    for n in range(Nt-1, -1, -1):
        pi_layer = policy[n+1,:]   
        lower, diag, upper = build_operator_coeffs(pi_layer)

        sub = -dt * lower
        main = 1.0 - dt * diag
        sup = -dt * upper
        rhs = u[n+1,:].copy()

        c_prime = np.zeros(N-1)
        d_prime = np.zeros(N)
        c_prime[0] = sup[0] / main[0]
        d_prime[0] = rhs[0] / main[0]
        for i in range(1, N-1):
            denom = main[i] - sub[i-1] * c_prime[i-1]
            c_prime[i] = sup[i] / denom
            d_prime[i] = (rhs[i] - sub[i-1] * d_prime[i-1]) / denom
        denom = main[N-1] - sub[N-2] * c_prime[N-2]
        d_prime[N-1] = (rhs[N-1] - sub[N-2] * d_prime[N-2]) / denom
        u_curr = np.zeros(N)
        u_curr[-1] = d_prime[-1]
        for i in range(N-2, -1, -1):
            u_curr[i] = d_prime[i] - c_prime[i] * u_curr[i+1]
        u[n,:] = u_curr

    return u

def policy_iteration_for_y(y):

    policy = np.zeros((Nt+1, Nw))
    u_terminal = terminal_f(w_grid, y)

    for it in range(max_policy_iters):
        u = solve_linear_backward_with_policy(u_terminal, policy)

        pi_new = np.zeros_like(policy)
        for n in range(Nt+1):
            u_n = u[n,:]
            u_w = np.zeros(Nw)
            u_ww = np.zeros(Nw)
            u_w[1:-1] = (u_n[2:] - u_n[:-2]) / (2.0 * dw)
            u_ww[1:-1] = (u_n[2:] - 2.0*u_n[1:-1] + u_n[:-2]) / (dw * dw)
            u_w[0] = (u_n[1] - u_n[0]) / dw
            u_w[-1] = (u_n[-1] - u_n[-2]) / dw
            u_ww[0] = (u_n[2] - 2.0*u_n[1] + u_n[0]) / (dw * dw)
            u_ww[-1] = (u_n[-1] - 2.0*u_n[-2] + u_n[-3]) / (dw * dw)

            mu_bar = mu - r
            B = w_grid * mu_bar * u_w       
            C = w_grid * w_grid * (sigma**2) * u_ww  
            denom = C + gamma
            denom = np.maximum(denom, gamma)
            pi_opt = - B / denom
            pi_opt = np.clip(pi_opt, -clip_pi, clip_pi)
            pi_new[n,:] = pi_opt

        supdiff = np.max(np.abs(pi_new - policy))
        policy = 0.5 * (policy + pi_new)   
        print(f"[policy_iter] iter {it+1}, supdiff={supdiff:.3e}")
        print(f"[policy_iter] it={it+1}, supdiff={supdiff:.3e}, pi_mean={np.mean(policy):.3f}, "
        f"u_ww_min={np.min(u_ww):.3e}, u_ww_max={np.max(u_ww):.3e}, ")
        if supdiff < policy_tol:
            print("[policy_iter] converged")
            break
    else:
        print("[policy_iter] max iterations reached")

    u = solve_linear_backward_with_policy(u_terminal, policy)
    return u, policy


def solve_gradient_given_policy(policy, y):
    wT = terminal_df_dy(w_grid, y)
    wsol = solve_linear_backward_with_policy(wT, policy)  
    interp = interp1d(w_grid, wsol[0,:], kind='cubic', fill_value='extrapolate')
    return float(interp(W0)), wsol

def outer_optimization(y0=0.0):
    y = y0
    history = []
    for it in range(outer_iters):
        print(f"\n=== Outer iter {it+1}, y={y:.6f} ===")

        u_sol, policy = policy_iteration_for_y(y)
        interp_u0 = interp1d(w_grid, u_sol[0,:], kind='cubic', fill_value='extrapolate')
        Vy = float(interp_u0(W0))

        grad, wsol = solve_gradient_given_policy(policy, y)
        print(f"V(y)={Vy:.6f}, DV(y)={grad:.6f}")

        y = y - outer_lr * grad
        history.append((y, Vy, grad))
    return y, history, u_sol, policy, wsol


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

        t0 = time.time()
        # ______________________________________________________________

        y_opt, history, u_sol, policy_opt, wsol = outer_optimization(y0)   
        np.save(f"policy_lambda_drift(0.11)1{lam_val:.2f}.npy", policy_opt)
        # policy_opt = np.load(f"policy_lambda_drift(0.11){lam_val:.2f}.npy")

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

if __name__ == "__main__":

    lambda_list = [0.0,0.05,0.1,0.25,0.5,0.75,1.0]
    mc_sims = 50000
    mc_steps = Nt    

    results = compute_frontier_for_lambdas(lambda_list, y0=0.0, mc_sims=mc_sims, mc_steps=mc_steps)

    means_dyn = [r['mean_pct'] for r in results]
    cvars_dyn = [r['CVaR_pct'] for r in results]

    means_static, cvars_static, pi_range = static_frontier(mu, r, sigma, T, alpha=alpha)

    plt.figure(figsize=(7,5))
    plt.plot(means_dyn, cvars_dyn, marker='o', linewidth=2, label="Dynamic (feedback control)")
    plt.plot(means_static, cvars_static, linestyle="--", linewidth=2, label="Static (constant pi)")
    for i, lam_val in enumerate(lambda_list):
        plt.text(means_dyn[i],cvars_dyn[i], f" λ={lam_val}", fontsize=9)
    plt.xlabel("Expected log-return [%]")
    plt.ylabel("CVaR of log-return (loss) [%]")
    plt.title("Efficient Frontier: Dynamic vs Static")
    plt.legend()
    plt.grid(True)
    xmin, xmax = plt.xlim()
    plt.xticks(np.arange(np.floor(xmin), np.ceil(xmax)+1, 2))
    plt.show()
    

    print("\nFrontier table (lambda, mean_log_return_pct, CVaR_loss_pct):")
    for r in results:
        print(r['lambda'], r['mean_pct'], r['CVaR_pct'])
