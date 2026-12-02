"""
Question 2: GMM-based color image segmentation.

Features per pixel: [row, col, R, G, B], each normalized to [0, 1].
Model order K chosen by 10-fold CV maximizing mean validation log-likelihood.
Each pixel is labelled with its MAP component.

Usage:  python q2_gmm_segmentation.py path/to/bsds_image.jpg
        (e.g. download 42049.jpg from the BSDS300 page)
If no path is given / file is missing, a sample image bundled with
scikit-learn is used ONLY as a stand-in so the pipeline can be tested.
"""
import json
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEED = 7
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------------
# Load and (optionally) downsample the image
# ---------------------------------------------------------------------------
path = sys.argv[1] if len(sys.argv) > 1 else "42049.jpg"
if os.path.exists(path):
    img_full = Image.open(path).convert("RGB")
    source = os.path.basename(path)
else:
    from sklearn.datasets import load_sample_image
    print(f"WARNING: '{path}' not found -> using sklearn sample image as a stand-in.")
    img_full = Image.fromarray(load_sample_image("china.jpg"))
    source = "sklearn sample image (stand-in)"

DOWNSAMPLE = 4                      # keep every 4th pixel in each direction (compute budget)
w, h = img_full.size
img = np.asarray(img_full.resize((w // DOWNSAMPLE, h // DOWNSAMPLE), Image.BILINEAR),
                 dtype=float)
H, W, _ = img.shape
print(f"Image: {source}, original {h}x{w}, used {H}x{W} = {H*W} pixels")

# ---------------------------------------------------------------------------
# 5-D feature vectors, each feature min-max normalized to [0, 1]
# ---------------------------------------------------------------------------
rows, cols = np.mgrid[0:H, 0:W]
raw = np.column_stack([rows.ravel(), cols.ravel(),
                       img[..., 0].ravel(), img[..., 1].ravel(), img[..., 2].ravel()])
# Dequantization: all five raw features are integers (pixel indices, 8-bit
# colors). Adding U(0,1) jitter of one quantization step is standard practice
# so that a continuous density (the GMM) is fitted to continuous data.
rng = np.random.default_rng(SEED)
raw = raw + rng.uniform(0.0, 1.0, size=raw.shape)
mins, maxs = raw.min(axis=0), raw.max(axis=0)
X = (raw - mins) / np.where(maxs > mins, maxs - mins, 1.0)

# ---------------------------------------------------------------------------
# 10-fold CV for model order selection (objective: mean validation log-lik.)
# ---------------------------------------------------------------------------
K_grid = list(range(1, 11)) + [12, 14, 16, 18, 20, 24, 28]
kf = KFold(n_splits=10, shuffle=True, random_state=SEED)


def make_gmm(K):
    # Maximum-likelihood fit via EM; small reg_covar keeps covariances PD
    return GaussianMixture(n_components=K, covariance_type="full", n_init=2,
                           max_iter=300, reg_covar=1e-6, random_state=SEED)


cv_ll = np.zeros((len(K_grid), 10))     # average log-likelihood per sample
for i, K in enumerate(K_grid):
    for f, (tr, va) in enumerate(kf.split(X)):
        cv_ll[i, f] = make_gmm(K).fit(X[tr]).score(X[va])
    print(f"K = {K:2d}: mean validation log-likelihood = {cv_ll[i].mean():.4f} "
          f"(std {cv_ll[i].std():.4f})")

mean_ll, std_ll = cv_ll.mean(axis=1), cv_ll.std(axis=1)
K_best = K_grid[int(np.argmax(mean_ll))]
print(f"Selected model order K* = {K_best}")
# Secondary diagnostic (not used for selection): smallest K whose mean
# validation log-likelihood is within one standard error of the best.
se_best = std_ll[K_grid.index(K_best)] / np.sqrt(10)
K_1se = next(K for K, m in zip(K_grid, mean_ll) if m >= mean_ll.max() - se_best)
print(f"One-standard-error diagnostic: K = {K_1se}")

# ---------------------------------------------------------------------------
# Final GMM on all pixels, MAP component labels
# ---------------------------------------------------------------------------
gmm = make_gmm(K_best).fit(X)
labels = gmm.predict(X).reshape(H, W)        # argmax_k p(k | x)
post = gmm.predict_proba(X).max(axis=1).reshape(H, W)

# Grayscale label image with labels spread uniformly over [0, 255]
used = np.unique(labels)
remap = {lab: i for i, lab in enumerate(used)}
gray = np.vectorize(remap.get)(labels).astype(float)
gray = gray / max(len(used) - 1, 1) * 255.0

json.dump({"source": source, "H": H, "W": W, "K_grid": K_grid,
           "mean_ll": mean_ll.tolist(), "std_ll": std_ll.tolist(),
           "K_best": K_best, "K_1se": K_1se, "segments_used": int(len(used)),
           "mixture_weights": np.sort(gmm.weights_)[::-1].round(4).tolist()},
          open("results/q2_results.json", "w"), indent=2)

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.errorbar(K_grid, mean_ll, yerr=std_ll / np.sqrt(10), marker="o", capsize=3)
ax.plot(K_best, mean_ll[K_grid.index(K_best)], "r*", ms=15, label=f"selected K = {K_best}")
ax.set_xlabel("Number of Gaussian components K")
ax.set_ylabel("Mean validation log-likelihood\nper pixel")
ax.set_title("GMM model-order selection (10-fold CV)")
ax.legend()
fig.tight_layout(); fig.savefig("figures/q2_cv_loglik.pdf"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
axes[0].imshow(img.astype(np.uint8)); axes[0].set_title("Original (downsampled)")
axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255); axes[1].set_title(f"GMM labels (K = {K_best})")
im = axes[2].imshow(post, cmap="magma", vmin=0, vmax=1); axes[2].set_title("Max posterior $p(k^*|x)$")
fig.colorbar(im, ax=axes[2], fraction=0.035)
for a in axes:
    a.axis("off")
fig.tight_layout(); fig.savefig("figures/q2_segmentation.pdf"); plt.close(fig)

print("Done. Figures in ./figures, numbers in ./results/q2_results.json")

# ---------------------------------------------------------------------------
# Export numbers as LaTeX macros so report.tex always matches this run
# ---------------------------------------------------------------------------
with open("results/q2_numbers.tex", "w") as f:
    for k, v in {"ImgSource": source.replace("_", r"\_"), "ImgOrigH": h, "ImgOrigW": w,
                 "ImgH": H, "ImgW": W, "NPix": H * W, "Downsample": DOWNSAMPLE,
                 "KBest": K_best, "KOneSE": K_1se, "KMax": max(K_grid),
                 "BestLL": f"{mean_ll.max():.3f}"}.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open("results/q2_cv_table.tex", "w") as f:
    f.write("\\begin{tabular}{rcc}\n\\toprule\n$K$ & mean val.\\ log-lik. & std \\\\\n\\midrule\n")
    for K, m, s in zip(K_grid, mean_ll, std_ll):
        row = f"{K} & {m:.3f} & {s:.3f}"
        f.write((f"\\textbf{{{K}}} & \\textbf{{{m:.3f}}} & {s:.3f}" if K == K_best else row) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
