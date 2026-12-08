# Figures for the slides, built from results/ written by run.py. run.py offers to call this at the end.
# Plot without re-running run.py:  uv run python -m src.plot  #from the repo root
# Saves to results/figures/: heatmap, gap_to_patchcore, image_vs_pixel, runtime, confusion_matrix, examples, defect_recall, class_distribution.
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.data import MANIFEST_PATH, load_split
from src.evaluate import image_scores

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "figures"
CATEGORIES = ["grid", "wood", "bottle", "transistor", "carpet", "leather", "zipper", "tile"]
from run import LABELS, STEPS as _STEPS

STEPS = list(_STEPS)  # baseline, baseline_prep, baseline_prep_aug, specific, specific_prep, specific_prep_aug, patchcore
CLASSICAL = STEPS[:-1]
COLORS = {"baseline": "#bdbdbd", "baseline_prep": "#8c8c8c", "baseline_prep_aug": "#4d4d4d",
          "specific": "#fdae6b", "specific_prep": "#f58518", "specific_prep_aug": "#b35806", "patchcore": "#2ca02c"}


def metrics(step, c):
    p = RESULTS / step / c / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def load(step, c):
    # test maps + image-level predictions at the Val threshold
    d = np.load(RESULTS / step / c / "maps.npz")
    maps = d["test_maps"].astype(np.float32)
    scores = image_scores(maps)
    thr = metrics(step, c)["threshold"]
    return dict(maps=maps, labels=d["test_labels"], scores=scores, thr=thr, pred=scores >= thr)


def best_classical(c):
    # classical step with the best image AUROC on Val (Test stays untouched)
    def val_auroc(s):
        d = np.load(RESULTS / s / c / "maps.npz")
        return roc_auc_score(d["val_labels"], image_scores(d["val_maps"].astype(np.float32)))
    done = [s for s in CLASSICAL if metrics(s, c)]
    return max(done, key=val_auroc) if done else None


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def heatmap():
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#dddddd")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, key, title in zip(axes, ["image_auroc", "pixel_auroc"], ["Image AUROC", "Pixel AUROC"]):
        m = np.full((len(CATEGORIES), len(STEPS)), np.nan)
        for i, c in enumerate(CATEGORIES):
            for j, s in enumerate(STEPS):
                if metrics(s, c):
                    m[i, j] = metrics(s, c)[key]
        im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0.4, vmax=1)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, "-" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                    color="white" if v < 0.75 else "black")
        ax.set(title=title, xticks=range(len(STEPS)), yticks=range(len(CATEGORIES)))
        ax.set_xticklabels([LABELS[s] for s in STEPS], rotation=30, ha="right")
        ax.set_yticklabels(CATEGORIES)
    fig.colorbar(im, ax=axes, shrink=0.8)
    save(fig, "heatmap")


def gap_to_patchcore():
    cats, gaps, steps = [], [], []
    for c in CATEGORIES:
        s = best_classical(c)
        if s and metrics("patchcore", c):
            cats.append(c)
            steps.append(s)
            gaps.append(metrics("patchcore", c)["image_auroc"] - metrics(s, c)["image_auroc"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cats, gaps, color=[COLORS[s] for s in steps])
    ax.axhline(0.05, ls="--", color="k")
    ax.text(len(cats) - 0.5, 0.065, "H2 target: gap <= 0.05", ha="right")
    ax.legend(handles=[Patch(color=COLORS[s], label=LABELS[s]) for s in CLASSICAL], title="Best classical row", loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set(ylabel="PatchCore - best classical (image AUROC)", title="Gap to PatchCore")
    save(fig, "gap_to_patchcore")


def image_vs_pixel():
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for s in STEPS:
        pts = [(metrics(s, c)["image_auroc"], metrics(s, c)["pixel_auroc"]) for c in CATEGORIES if metrics(s, c)]
        if pts:
            ax.scatter(*zip(*pts), color=COLORS[s], label=LABELS[s], s=45)
    ax.plot([0.3, 1], [0.3, 1], "k:", lw=1)
    ax.set(xlabel="Image AUROC (is it defective?)", ylabel="Pixel AUROC (where?)", title="One dot per category", xlim=(0.3, 1.02), ylim=(0.3, 1.02))
    ax.legend()
    save(fig, "image_vs_pixel")


def runtime():
    # inference = ms per image over Val + Test; fit = seconds on Train (log scale: PatchCore is much slower)
    if not any((metrics(s, c) or {}).get("ms_per_image") for s in STEPS for c in CATEGORIES):
        print("runtime: no timing in results yet, re-run run.py")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title in zip(axes, ["ms_per_image", "fit_seconds"], ["Inference (ms per image)", "Fit on Train (seconds)"]):
        for j, s in enumerate(STEPS):
            vals = [(metrics(s, c) or {}).get(key, np.nan) for c in CATEGORIES]
            ax.bar(np.arange(len(CATEGORIES)) + (j - 3) * 0.11, vals, 0.11, color=COLORS[s], label=LABELS[s])
        ax.set(title=title, yscale="log", xticks=range(len(CATEGORIES)))
        ax.set_xticklabels(CATEGORIES, rotation=30, ha="right")
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Classical methods run on CPU, PatchCore on the GPU; one laptop, so read as rough")
    save(fig, "runtime")


def confusion_matrix():
    classical, patchcore, used = np.zeros((2, 2), int), np.zeros((2, 2), int), 0
    for c in CATEGORIES:
        s = best_classical(c)
        if s and metrics("patchcore", c):
            classical += np.array(metrics(s, c)["confusion_matrix"])
            patchcore += np.array(metrics("patchcore", c)["confusion_matrix"])
            used += 1
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, cm, title in zip(axes, [classical, patchcore], ["Best classical (per category)", "PatchCore"]):
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)  # colour = row share
        for (i, j), n in np.ndenumerate(cm):
            ax.text(j, i, n, ha="center", va="center", fontsize=16, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=["good", "defect"], yticklabels=["good", "defect"], xlabel="Predicted", ylabel="True")
    fig.suptitle(f"Test set, {used} categories summed")
    save(fig, "confusion_matrix")


def examples():
    # one row per category, 3 success + 3 failure.
    # success: both flag the image and the classical peak lies inside the defect.
    # failure: classical misses a defect; rows where PatchCore misses too come first (the template asks for both wrong)
    succ, fail = [], []
    for c in CATEGORIES:
        s = best_classical(c)
        if not (s and metrics("patchcore", c)):
            continue
        cl, pc = load(s, c), load("patchcore", c)
        masks = np.array([m for _, _, m in load_split(c, "test")])
        peak = [np.unravel_index(m.argmax(), m.shape) for m in cl["maps"]]
        hit = np.array([masks[i][p] > 0 for i, p in enumerate(peak)])
        pos, ratio = cl["labels"] == 1, cl["scores"] / cl["thr"]
        ok = np.flatnonzero(pos & cl["pred"] & pc["pred"] & hit)
        both, only = np.flatnonzero(pos & ~cl["pred"] & ~pc["pred"]), np.flatnonzero(pos & ~cl["pred"] & pc["pred"])
        if len(ok):
            succ.append((-ratio[ok].max(), c, s, ok[ratio[ok].argmax()]))
        if len(both):
            fail.append((0, ratio[both].min(), c, s, both[ratio[both].argmin()]))
        elif len(only):
            fail.append((1, ratio[only].min(), c, s, only[ratio[only].argmin()]))
    fail.sort()
    rows = [("SUCCESS", *r[1:]) for r in sorted(succ)[:3]] + [("FAILURE" if r[0] == 0 else "FAILURE (P ok)", *r[2:]) for r in fail[:3]]
    if not rows:
        return
    def draw(rows, name):
        fig, axes = plt.subplots(len(rows), 4, figsize=(10, 2.7 * len(rows)), squeeze=False)
        for r, (kind, c, s, i) in enumerate(rows):
            img, _, mask = list(load_split(c, "test"))[i]
            cl, pc = load(s, c), load("patchcore", c)
            say = lambda d: "flagged defect" if d["pred"][i] else "called good"
            panels = [("image", img, None, ""), ("ground truth", mask, "gray", ""),
                      (f"{LABELS[s]} map", cl["maps"][i], "inferno", say(cl)), ("P map", pc["maps"][i], "inferno", say(pc))]
            for k, (title, data, cmap, note) in enumerate(panels):
                axes[r, k].imshow(data, cmap=cmap)
                axes[r, k].set(xticks=[], yticks=[], xlabel=note)
                if r == 0:
                    axes[r, k].set_title(title)
            axes[r, 0].set_ylabel(f"{kind}\n{c}", fontsize=10)
        save(fig, name)

    draw(rows, "examples")
    draw([r for r in rows if r[0] == "SUCCESS"], "examples_success")  # slide 15
    draw([r for r in rows if r[0] != "SUCCESS"], "examples_failure")  # slide 16


def defect_recall():
    # image-level recall per defect type: how many defective images each method flags
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    types_by_cat = {c: [x["defect_type"] for x in json.loads(MANIFEST_PATH.read_text())["categories"][c]["test"]] for c in CATEGORIES}
    for ax, c in zip(axes.ravel(), CATEGORIES):
        s = best_classical(c)
        if not (s and metrics("patchcore", c)):
            ax.axis("off")
            continue
        types, preds = np.array(types_by_cat[c]), {k: load(k, c)["pred"] for k in (s, "patchcore")}
        defects = sorted(set(types) - {"good"})
        for j, k in enumerate((s, "patchcore")):
            ax.bar(np.arange(len(defects)) + j * 0.4, [preds[k][types == d].mean() for d in defects], 0.4, color=COLORS[k], label=LABELS[k])
        ax.set(title=c, ylim=(0, 1.3), yticks=[0, 0.5, 1], xticks=np.arange(len(defects)) + 0.2)
        ax.set_xticklabels(defects, rotation=40, ha="right", fontsize=8)
        ax.legend(fontsize=7, ncol=2, loc="upper center")
    fig.suptitle("Recall per defect type (image level, Test)")
    save(fig, "defect_recall")


def class_distribution():
    # good vs defective image counts per category and split (needs only the split manifest)
    cats = json.loads(MANIFEST_PATH.read_text())["categories"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, constrained_layout=True)
    x = np.arange(len(CATEGORIES))
    for ax, split in zip(axes, ["train", "val", "test"]):
        good = [sum(s["label"] == 0 for s in cats[c][split]) for c in CATEGORIES]
        bad = [sum(s["label"] == 1 for s in cats[c][split]) for c in CATEGORIES]
        ax.bar(x, good, label="good", color="#4c78a8")
        ax.bar(x, bad, bottom=good, label="defective", color="#e45756")
        ax.set_title(split.capitalize())
        ax.set_xticks(x, CATEGORIES, rotation=45, ha="right")
    axes[0].set_ylabel("images")
    axes[0].set_ylim(top=310)  # Carpet Train has 280
    axes[-1].legend()
    save(fig, "class_distribution")


def main():
    for fn in (class_distribution, heatmap, gap_to_patchcore, image_vs_pixel, runtime, confusion_matrix, examples, defect_recall):
        fn()


if __name__ == "__main__":
    main()
