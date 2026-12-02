"""
Question 1: SVM (Gaussian kernel) and single-hidden-layer MLP classifiers
on two concentric noisy rings, with 10-fold cross-validation for
hyperparameter selection and 0-1 loss (probability of error) evaluation.

Usage:  python q1_svm_mlp.py
Outputs: figures/*.pdf and results/q1_results.json
"""
import json
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 7
rng = np.random.default_rng(SEED)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------------------
# Data generation:  x = r_l [cos(theta), sin(theta)]^T + n
# ---------------------------------------------------------------------------
def generate_data(n, r_minus=2.0, r_plus=4.0, sigma=1.0, rng=rng):
    labels = rng.choice([-1, 1], size=n)              # equal priors
    theta = rng.uniform(-np.pi, np.pi, size=n)
    r = np.where(labels == -1, r_minus, r_plus)
    X = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    X += rng.normal(0.0, sigma, size=X.shape)
    return X, labels


X_train, y_train = generate_data(1000)
X_test, y_test = generate_data(10000)

kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)


def cv_error(model, X, y):
    """Mean and std of the 10-fold validation probability of error."""
    acc = cross_val_score(model, X, y, cv=kfold, scoring="accuracy", n_jobs=-1)
    err = 1.0 - acc
    return err.mean(), err.std()


# ---------------------------------------------------------------------------
# Reference: (approximately) optimal classifier
# Because of angular symmetry the Bayes boundary is a circle ||x|| = rho*.
# We estimate the radius by a fine 1-D search on a large independent sample.
# ---------------------------------------------------------------------------
X_ref, y_ref = generate_data(200000)
radii = np.linspace(2.0, 4.0, 401)
norms = np.linalg.norm(X_ref, axis=1)
ref_err = [np.mean(np.where(norms > rho, 1, -1) != y_ref) for rho in radii]
rho_star = radii[int(np.argmin(ref_err))]
bayes_test_err = np.mean(np.where(np.linalg.norm(X_test, axis=1) > rho_star, 1, -1) != y_test)
print(f"Circular reference boundary: rho* = {rho_star:.3f}, "
      f"test error = {bayes_test_err:.4f}")

# ---------------------------------------------------------------------------
# SVM: grid over box constraint C and Gaussian kernel width sigma_k
# sklearn's RBF kernel is exp(-gamma ||x-x'||^2) so gamma = 1 / (2 sigma_k^2)
# ---------------------------------------------------------------------------
C_grid = np.logspace(-2, 3, 11)
width_grid = np.logspace(-1, 1.3, 11)          # kernel widths ~0.1 ... 20
svm_mean = np.zeros((len(C_grid), len(width_grid)))
svm_std = np.zeros_like(svm_mean)
for i, C in enumerate(C_grid):
    for j, w in enumerate(width_grid):
        svm = SVC(C=C, kernel="rbf", gamma=1.0 / (2 * w ** 2))
        svm_mean[i, j], svm_std[i, j] = cv_error(svm, X_train, y_train)
i_best, j_best = np.unravel_index(np.argmin(svm_mean), svm_mean.shape)
C_best, w_best = C_grid[i_best], width_grid[j_best]
print(f"SVM best: C = {C_best:.4g}, width = {w_best:.4g}, "
      f"CV error = {svm_mean[i_best, j_best]:.4f}")

# ---------------------------------------------------------------------------
# MLP: one hidden layer; select number of perceptrons (and activation, optional)
# Output layer is logistic (softmax) trained with cross-entropy, which is a
# surrogate for 0-1 loss; the decision is the MAP class.
# ---------------------------------------------------------------------------
P_grid = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32]
activations = ["relu", "tanh", "logistic"]


def make_mlp(P, act):
    return MLPClassifier(hidden_layer_sizes=(P,), activation=act,
                         solver="lbfgs", alpha=1e-3, max_iter=3000,
                         random_state=SEED)


mlp_mean = {a: [] for a in activations}
mlp_std = {a: [] for a in activations}
for act in activations:
    for P in P_grid:
        m, s = cv_error(make_mlp(P, act), X_train, y_train)
        mlp_mean[act].append(m)
        mlp_std[act].append(s)
    print(f"MLP ({act}) CV errors:", np.round(mlp_mean[act], 4))

best_act, best_P, best_mlp_cv = None, None, np.inf
for act in activations:
    k = int(np.argmin(mlp_mean[act]))
    if mlp_mean[act][k] < best_mlp_cv:
        best_act, best_P, best_mlp_cv = act, P_grid[k], mlp_mean[act][k]
print(f"MLP best: activation = {best_act}, P = {best_P}, CV error = {best_mlp_cv:.4f}")

# ---------------------------------------------------------------------------
# Final training on all 1000 samples, evaluation on 10000 test samples
# ---------------------------------------------------------------------------
svm_final = SVC(C=C_best, kernel="rbf", gamma=1.0 / (2 * w_best ** 2)).fit(X_train, y_train)
mlp_final = make_mlp(best_P, best_act).fit(X_train, y_train)

results = {"rho_star": rho_star, "bayes_test_error": bayes_test_err}
for name, model in [("SVM", svm_final), ("MLP", mlp_final)]:
    pred = model.predict(X_test)
    err = np.mean(pred != y_test)
    # 95% confidence interval (normal approximation of a binomial proportion)
    ci = 1.96 * np.sqrt(err * (1 - err) / len(y_test))
    cm = np.array([[np.sum((pred == p) & (y_test == t)) for t in (-1, 1)] for p in (-1, 1)])
    results[name] = {"test_error": err, "ci95": ci, "confusion": cm.tolist(),
                     "n_support": int(model.n_support_.sum()) if name == "SVM" else None}
    print(f"{name}: test P(error) = {err:.4f} +/- {ci:.4f}")

results["SVM"].update({"C": C_best, "width": w_best, "gamma": 1 / (2 * w_best ** 2),
                       "cv_error": svm_mean[i_best, j_best], "cv_std": svm_std[i_best, j_best]})
k_best = P_grid.index(best_P)
results["MLP"].update({"P": best_P, "activation": best_act, "cv_error": best_mlp_cv,
                       "cv_std": mlp_std[best_act][k_best]})
results["mlp_cv_table"] = {a: dict(zip(map(str, P_grid), map(float, mlp_mean[a]))) for a in activations}
with open("results/q1_results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10})

# Training data
fig, ax = plt.subplots(figsize=(4.5, 4.5))
for lab, c, mk in [(-1, "tab:blue", "o"), (1, "tab:red", "^")]:
    sel = y_train == lab
    ax.scatter(*X_train[sel].T, s=8, c=c, marker=mk, alpha=0.6, label=f"class {lab:+d}")
ax.set_aspect("equal"); ax.legend(); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_title("Training data (N = 1000)")
fig.tight_layout(); fig.savefig("figures/q1_train_data.pdf"); plt.close(fig)

# SVM CV heat map
fig, ax = plt.subplots(figsize=(6, 4.6))
im = ax.imshow(svm_mean, origin="lower", cmap="viridis", aspect="auto")
ax.set_xticks(range(len(width_grid)))
ax.set_xticklabels([f"{w:.2g}" for w in width_grid], rotation=45)
ax.set_yticks(range(len(C_grid)))
ax.set_yticklabels([f"{c:.2g}" for c in C_grid])
ax.set_xlabel(r"Gaussian kernel width $\sigma_k$"); ax.set_ylabel("Box constraint $C$")
ax.plot(j_best, i_best, "r*", ms=15, label="minimum")
ax.legend(loc="upper right")
fig.colorbar(im, ax=ax, label="10-fold CV P(error)")
ax.set_title("SVM hyperparameter search")
fig.tight_layout(); fig.savefig("figures/q1_svm_cv_heatmap.pdf"); plt.close(fig)

# SVM CV slices through the optimum
fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
axes[0].errorbar(width_grid, svm_mean[i_best], yerr=svm_std[i_best] / np.sqrt(10), marker="o", capsize=3)
axes[0].set_xscale("log"); axes[0].set_xlabel(r"$\sigma_k$ (with best $C$)")
axes[0].axvline(w_best, color="r", ls="--")
axes[1].errorbar(C_grid, svm_mean[:, j_best], yerr=svm_std[:, j_best] / np.sqrt(10), marker="o", capsize=3)
axes[1].set_xscale("log"); axes[1].set_xlabel(r"$C$ (with best $\sigma_k$)")
axes[1].axvline(C_best, color="r", ls="--")
for a in axes:
    a.set_ylabel("CV P(error)"); a.axhline(bayes_test_err, color="gray", ls=":", label="circular reference")
    a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/q1_svm_cv_slices.pdf"); plt.close(fig)

# MLP CV curves
fig, ax = plt.subplots(figsize=(6, 3.8))
for act, mk in zip(activations, ["o", "s", "^"]):
    ax.errorbar(P_grid, mlp_mean[act], yerr=np.array(mlp_std[act]) / np.sqrt(10),
                marker=mk, capsize=3, label=act)
ax.plot(best_P, best_mlp_cv, "r*", ms=15, label="selected")
ax.axhline(bayes_test_err, color="gray", ls=":", label="circular reference")
ax.set_xlabel("Number of hidden perceptrons $P$"); ax.set_ylabel("10-fold CV P(error)")
ax.set_title("MLP model-order selection")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/q1_mlp_cv.pdf"); plt.close(fig)

# Test-set decision boundaries
xx, yy = np.meshgrid(np.linspace(-8, 8, 400), np.linspace(-8, 8, 400))
grid = np.column_stack([xx.ravel(), yy.ravel()])
t = np.linspace(0, 2 * np.pi, 400)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, (name, model) in zip(axes, [("SVM", svm_final), ("MLP", mlp_final)]):
    pred = model.predict(X_test)
    correct = pred == y_test
    Z = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-2, 0, 2], colors=["#dbe8f5", "#f8dcdc"], alpha=0.7)
    ax.contour(xx, yy, Z, levels=[0], colors="k", linewidths=1.5)
    ax.scatter(*X_test[correct].T, s=2, c="tab:green", alpha=0.35, label="correct")
    ax.scatter(*X_test[~correct].T, s=3, c="tab:red", alpha=0.7, label="error")
    ax.plot(rho_star * np.cos(t), rho_star * np.sin(t), "m--", lw=1.2, label=fr"circle $\rho^*={rho_star:.2f}$")
    ax.set_aspect("equal"); ax.set_xlim(-8, 8); ax.set_ylim(-8, 8)
    ax.set_title(f"{name}: test P(error) = {results[name]['test_error']:.4f}")
    ax.legend(loc="lower right", fontsize=8, markerscale=4)
fig.tight_layout(); fig.savefig("figures/q1_test_boundaries.pdf"); plt.close(fig)

print("Done. Figures in ./figures, numbers in ./results/q1_results.json")

# ---------------------------------------------------------------------------
# Export numbers as LaTeX macros so report.tex always matches this run
# ---------------------------------------------------------------------------
S, M = results["SVM"], results["MLP"]
macros = {
    "RhoStar": f"{rho_star:.2f}", "BayesErr": f"{bayes_test_err:.4f}",
    "SvmC": f"{C_best:.3g}", "SvmWidth": f"{w_best:.3g}", "SvmGamma": f"{S['gamma']:.3g}",
    "SvmCv": f"{S['cv_error']:.4f}", "SvmCvStd": f"{S['cv_std']:.4f}",
    "SvmTest": f"{S['test_error']:.4f}", "SvmCI": f"{S['ci95']:.4f}", "SvmNSV": str(S["n_support"]),
    "MlpP": str(best_P), "MlpAct": best_act,
    "MlpCv": f"{M['cv_error']:.4f}", "MlpCvStd": f"{M['cv_std']:.4f}",
    "MlpTest": f"{M['test_error']:.4f}", "MlpCI": f"{M['ci95']:.4f}",
}
for name in ("SVM", "MLP"):
    cm = results[name]["confusion"]
    for a, pa in enumerate(("Neg", "Pos")):
        for b, tb in enumerate(("Neg", "Pos")):
            macros[f"{name.capitalize()}Cm{pa}{tb}"] = str(cm[a][b])
with open("results/q1_numbers.tex", "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

with open("results/q1_mlp_table.tex", "w") as f:
    f.write("\\begin{tabular}{r" + "c" * len(activations) + "}\n\\toprule\n")
    f.write("$P$ & " + " & ".join(activations) + " \\\\\n\\midrule\n")
    for k, P in enumerate(P_grid):
        cells = []
        for act in activations:
            v = f"{mlp_mean[act][k]:.3f}"
            cells.append(f"\\textbf{{{v}}}" if (act == best_act and P == best_P) else v)
        f.write(f"{P} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
