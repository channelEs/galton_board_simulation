import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, norm
import os

def galton_board_simulation(n_levels, n_balls):
    rights = np.random.binomial(n_levels, 0.5, size=n_balls)
    counts, _ = np.histogram(rights, bins=np.arange(-0.5, n_levels + 1.5, 1))
    return counts


def theoretical_binomial(n, N):
    k = np.arange(0, n + 1)
    p = binom.pmf(k, n, 0.5)
    expected = N * p
    return k, p, expected

def normal_approximation(n, N):
    mu, sigma = n / 2, np.sqrt(n / 4)
    k = np.arange(0, n + 1)
    pdf = norm.pdf(k, mu, sigma)
    pdf /= np.sum(pdf)
    return k, pdf, N * pdf

def mean_quadratic_error(p_binomial, p_normal):
    return np.mean((p_binomial - p_normal) ** 2)


# GENERATE PLOTS
def plot_results(k, empirical_counts, p_binomial, p_normal, N, n, output_dir):
    empirical_probs = empirical_counts / N
    plt.figure(figsize=(8, 5))

    # Empirical
    plt.bar(k, empirical_probs, width=0.8, alpha=0.5, label="Empirical (simulation)", color="skyblue", edgecolor="black")
    # Binomial
    plt.bar(k, p_binomial, width=0.4, alpha=0.6, label="Binomial p.m.f.", color="blue")
    # Normal
    plt.plot(k, p_normal, color="black", lw=2, label="Normal p.d.f. (approximation)")

    plt.xlabel("k (number of rights)")
    plt.ylabel("Probability $P(X=k)$")
    plt.title(f"Galton Board Simulation (n={n}, N={N})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save plots
    filename_base = os.path.join(output_dir, f"galton_n{n}_N{N}")
    plt.savefig(f"{filename_base}.png", dpi=300)
    plt.savefig(f"{filename_base}.pdf")
    plt.close()

# EXPERIMENT
if __name__ == "__main__":
    n_values=[10, 50, 100]
    N_values=[100, 1000, 10000]
    output_dir="figures"

    results = []
    os.makedirs(output_dir, exist_ok=True)

    for n in n_values:
        for N in N_values:
            counts = galton_board_simulation(n_levels=n, n_balls=N)
            k, p_bin, _ = theoretical_binomial(n, N)
            _, p_norm, _ = normal_approximation(n, N)

            mq_error = mean_quadratic_error(p_bin, p_norm)
            results.append((n, N, mq_error))

            print(f"n={n:3d}, N={N:6d} → MQE = {mq_error:.6e}")
            plot_results(k, counts, p_bin, p_norm, N, n, output_dir)

    # MSE
    csv_path = os.path.join(output_dir, "mse_summary.csv")
    with open(csv_path, "w") as f:
        f.write("n,N,MeanQuadraticError\n")
        for (n, N, e) in results:
            f.write(f"{n},{N},{e:.8e}\n")
    print(f"\nSaved MQE results to: {csv_path}")
