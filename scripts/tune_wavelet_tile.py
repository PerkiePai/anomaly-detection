"""Reproducible Train/Val search, followed by a separate frozen Test run.

python -m scripts.tune_wavelet_tile search
python -m scripts.tune_wavelet_tile test

The search never loads Test samples. Selection maximizes the arithmetic mean
of image and pixel AUROC on the full validation split. Image scoring and
threshold selection use src.evaluate without changing its defaults.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pywt
import sklearn
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from src.data import MANIFEST_PATH, load_split
from src.evaluate import SMOOTH_SIGMA, best_threshold, evaluate, image_scores
from src.methods.tile import Method as TileMethod
from src.methods.wavelet import Method as WaveletMethod

OUT = ROOT / "results" / "tuning_wavelet_tile"
CATEGORIES = ("wood", "leather", "tile")
WAVE_BASE = {"wavelet": "haar", "level": 2, "energy_window": 5,
             "dominance_ratio": 2.0, "eps": 1e-6, "variant": "baseline",
             "grain_consistency": 0.75, "grain_weight": 0.05, "grain_z": 3.0,
             "robust_floor": 0.1, "padding": 0, "scale_weights": None}
TILE_BASE = {"sigma": 25, "flatten": True, "local_window": 9, "eps": 1e-3,
             "variant": "baseline", "local_windows": None}
INCUMBENT = {"wood": {**WAVE_BASE, "level": 4}, "leather": WAVE_BASE.copy(),
             "tile": {**TILE_BASE, "local_window": 15}}


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_id(category, params):
    payload = json.dumps([category, params], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def model_for(category, params):
    return TileMethod(**params) if category == "tile" else WaveletMethod(category=category, **params)


def add(configs, category, origin, **overrides):
    params = {**(TILE_BASE if category == "tile" else WAVE_BASE), **overrides}
    key = config_id(category, params)
    if not any(row["id"] == key for row in configs):
        configs.append({"id": key, "category": category, "origin": origin, "params": params})


def initial_configs(category):
    configs = []
    add(configs, category, "incumbent_control", **INCUMBENT[category])
    add(configs, category, "original_control")
    # These configurations occur in existing tests. Their past numeric results
    # are not persisted, so rerun them rather than assuming they were executed.
    if category == "tile":
        prior = [{"local_windows": (3, 9)}, {"variant": "robust"},
                 {"variant": "robust", "local_windows": (3, 9)},
                 {"local_window": 3}, {"local_windows": (5, 15)},
                 {"variant": "robust", "local_window": 15}]
        for params in prior:
            add(configs, category, "previously_declared", **params)
        for variant in ("baseline", "robust"):
            for width in (1, 3, 5, 7, 9, 11, 15, 21, 31):
                add(configs, category, "new_window_grid", variant=variant, local_window=width)
            for windows in ((3, 9), (5, 15), (3, 15), (3, 9, 21), (5, 15, 31)):
                add(configs, category, "new_multiscale_grid", variant=variant, local_windows=windows)
            for sigma in (8, 15, 40, 60):
                for width in (9, 15):
                    add(configs, category, "new_illumination_grid", variant=variant, sigma=sigma, local_window=width)
            for width in (9, 15, 31):
                add(configs, category, "new_without_flattening", variant=variant, flatten=False, local_window=width)
    else:
        prior = [{"wavelet": "db4"}, {"variant": "robust"},
                 {"variant": "robust", "padding": 16},
                 {"variant": "robust", "wavelet": "db4", "padding": 16}]
        prior += ([{"level": 3}, {"variant": "robust", "level": 3}] if category == "wood" else
                  [{"energy_window": 3}, {"energy_window": 9}, {"scale_weights": (0, 1)},
                   {"variant": "robust", "energy_window": 3}])
        for params in prior:
            add(configs, category, "previously_declared", **params)
        for basis in ("haar", "db2", "db4", "sym4", "bior2.2"):
            for level in ((2, 3, 4) if category == "wood" else (1, 2, 3)):
                add(configs, category, "new_basis_depth_grid", wavelet=basis, level=level)
            for level in ((2, 3) if category == "wood" else (1, 2)):
                add(configs, category, "new_robust_basis_grid", wavelet=basis, level=level,
                    variant="robust", padding=16)
        if category == "wood":
            for basis, level in (("haar", 5), ("haar", 6), ("db2", 5), ("sym4", 5)):
                add(configs, category, "new_deeper_decomposition", wavelet=basis, level=level)
            for weights in ((1, 1, 0, 0), (0, 0, 1, 1), (1, 0.5, 0.25, 0.125), (0.25, 0.5, 1, 1)):
                add(configs, category, "new_scale_weights", level=4, scale_weights=weights)
            for padding in (16, 32):
                add(configs, category, "new_boundary_padding", level=4, padding=padding)
            for ratio in (1.5, 3.0, 4.0):
                for consistency in (0.5, 1.0):
                    add(configs, category, "new_grain_selection", level=4,
                        dominance_ratio=ratio, grain_consistency=consistency)
        else:
            for window in (1, 3, 7, 9, 15):
                add(configs, category, "new_energy_windows", energy_window=window)
            for level in (1, 3):
                for window in (3, 9):
                    add(configs, category, "new_depth_window_interaction", level=level, energy_window=window)
            for window in (3, 5, 9):
                add(configs, category, "new_level4_energy", level=4, energy_window=window)
            for weights in ((1, 0), (0, 1), (1, 2), (2, 1)):
                add(configs, category, "new_scale_weights", scale_weights=weights)
            for padding in (8, 16):
                add(configs, category, "new_boundary_padding", padding=padding)
    return configs


def refinements(category, leaders):
    configs = []
    for leader in leaders:
        p = leader["params"]
        if category == "tile":
            width = max(p["local_windows"] or (p["local_window"],))
            for change in (-4, -2, 2, 4):
                if width + change > 0:
                    add(configs, category, "refine_window", **{**p, "local_window": width + change, "local_windows": None})
            if p["flatten"]:
                for factor in (0.5, 1.5, 2):
                    add(configs, category, "refine_sigma", **{**p, "sigma": max(3, p["sigma"] * factor)})
            add(configs, category, "refine_calibration", **{**p, "variant": "robust" if p["variant"] == "baseline" else "baseline"})
            add(configs, category, "refine_multiscale", **{**p, "local_windows": (3, width) if width != 3 else (3, 15)})
        else:
            level = p["level"]
            for offset in (-1, 1):
                depth = level + offset
                if 1 <= depth <= pywt.dwt_max_level(256, pywt.Wavelet(p["wavelet"]).dec_len):
                    add(configs, category, "refine_depth", **{**p, "level": depth, "padding": 0, "scale_weights": None})
            for weights in (np.linspace(0.5, 1, level).tolist(), np.linspace(1, 0.5, level).tolist()):
                add(configs, category, "refine_scale_weights", **{**p, "scale_weights": weights})
            for padding in (2 ** level, 2 * 2 ** level):
                if padding <= 256:
                    add(configs, category, "refine_padding", **{**p, "padding": padding})
            if category == "leather":
                for delta in (-2, 2):
                    if p["energy_window"] + delta >= 1:
                        add(configs, category, "refine_energy_window", **{**p, "energy_window": p["energy_window"] + delta})
            if p["variant"] == "robust":
                for floor in (0.05, 0.2, 0.5):
                    add(configs, category, "refine_robust_floor", **{**p, "robust_floor": floor})
                if category == "wood":
                    for weight in (0, 0.2):
                        for z in (1.5, 5):
                            add(configs, category, "refine_grain_retention", **{**p, "grain_weight": weight, "grain_z": z})
    return configs


def validation_metrics(maps, samples):
    labels = np.array([sample[1] for sample in samples])
    masks = np.stack([sample[2] for sample in samples])
    scores = image_scores(maps)
    threshold = best_threshold(labels, scores)
    pred = scores >= threshold
    image_auc = float(roc_auc_score(labels, scores))
    pixel_auc = float(roc_auc_score(masks.ravel(), maps.ravel()))
    return {"image_auroc": image_auc, "pixel_auroc": pixel_auc,
            "balanced_auroc": (image_auc + pixel_auc) / 2,
            "val_f1": float(f1_score(labels, pred, zero_division=0)),
            "val_threshold": threshold,
            "confusion_matrix": confusion_matrix(labels, pred, labels=[0, 1]).tolist()}


def rank_key(row):
    # Python's stable sort preserves the incumbent's priority on exact metric ties.
    return tuple(-row[name] for name in ("balanced_auroc", "pixel_auroc", "image_auroc", "val_f1"))


def get_rows():
    path = OUT / "trials.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()] if path.exists() else []


def run_trial(config, train, validation):
    start = perf_counter()
    model = model_for(config["category"], config["params"])
    model.fit(train)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    maps = np.stack([model.score(image) for image, _, _ in validation])
    score_ms = (perf_counter() - start) * 1000 / len(validation)
    if maps.shape != (len(validation), 256, 256) or maps.dtype != np.float32:
        raise AssertionError("Invalid anomaly map shape/dtype")
    if not np.isfinite(maps).all() or (maps < 0).any():
        raise AssertionError("Invalid anomaly map values")
    return {**config, "status": "ok", **validation_metrics(maps, validation),
            "fit_seconds": fit_seconds, "score_ms": score_ms,
            "grain_bands": getattr(model, "grain_bands_", None)}


def execute(configs, train, validation, rows):
    done = {row["id"] for row in rows}
    for config in configs:
        if config["id"] in done:
            continue
        try:
            row = run_trial(config, train, validation)
        except ValueError as error:
            # Unsupported combinations are recorded, never silently discarded.
            row = {**config, "status": "invalid", "error": str(error)}
        with (OUT / "trials.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)
        if row["status"] == "ok":
            print(f"{config['category']:7s} {len(rows):3d} {config['origin']:29s} "
                  f"mean={row['balanced_auroc']:.5f} image={row['image_auroc']:.5f} "
                  f"pixel={row['pixel_auroc']:.5f} F1={row['val_f1']:.5f}", flush=True)
        else:
            print(f"INVALID {config['category']} {config['params']}: {row['error']}", flush=True)


def train_samples(category):
    samples = list(load_split(category, "train"))
    if not samples or any(label != 0 for _, label, _ in samples):
        raise AssertionError("Fitting requires nonempty good Train only")
    return [image for image, _, _ in samples]


def protocol():
    return {"selection_metric": "max mean(Image AUROC, Pixel AUROC) on full Validation",
            "tie_breakers": ["Pixel AUROC", "Image AUROC", "Val F1", "incumbent/earlier configuration"],
            "refinement_policy": "refine top 2 distinct stage-1 configurations per category; no Test feedback",
            "image_score": f"max Gaussian(raw_map, sigma={SMOOTH_SIGMA})",
            "pixel_score": "raw float32 maps, pooled across all full-resolution validation pixels",
            "threshold": "maximum F1 on Validation; fixed for Test",
            "validation_f1_note": "In-sample tuning estimate, optimistic; not held-out performance",
            "manifest_sha256": sha(MANIFEST_PATH),
            "experiment_script_sha256": sha(Path(__file__)),
            "source_sha256": {name: sha(ROOT / name) for name in
                              ("src/methods/wavelet.py", "src/methods/tile.py", "src/preprocess.py", "src/evaluate.py", "src/data.py")},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                         "pywavelets": pywt.__version__, "sklearn": sklearn.__version__}}


def search():
    if any((OUT / name).exists() for name in ("test_started.json", "test_results.partial.json", "test_results.json")):
        raise RuntimeError("Test evaluation started for this run; do not retune using its outcome")
    OUT.mkdir(parents=True, exist_ok=True)
    current_protocol = protocol()
    if (OUT / "protocol.json").exists():
        old = json.loads((OUT / "protocol.json").read_text("utf-8"))
        if old != current_protocol:
            raise RuntimeError("Source/data/environment changed during search; do not mix cached trials")
    else:
        write_json(OUT / "protocol.json", current_protocol)
    rows = get_rows()
    selected = {}
    for category in CATEGORIES:
        candidates = initial_configs(category)
        write_json(OUT / f"{category}_initial_plan.json", candidates)
        train = train_samples(category)
        validation = list(load_split(category, "val"))
        print(f"START {category}: train={len(train)}, val={len(validation)}, initial={len(candidates)}", flush=True)
        execute(candidates, train, validation, rows)
        initial_ids = {candidate["id"] for candidate in candidates}
        initial_results = sorted([row for row in rows if row["id"] in initial_ids and row["status"] == "ok"], key=rank_key)
        extra = refinements(category, initial_results[:2])
        write_json(OUT / f"{category}_refinement_plan.json", extra)
        execute(extra, train, validation, rows)
        results = sorted([row for row in rows if row["category"] == category and row["status"] == "ok"], key=rank_key)
        incumbent_id = config_id(category, INCUMBENT[category])
        control = next(row for row in results if row["id"] == incumbent_id)
        selected[category] = {"winner": results[0], "incumbent": control,
                              "best_image_auroc": max(results, key=lambda row: row["image_auroc"]),
                              "best_pixel_auroc": max(results, key=lambda row: row["pixel_auroc"]),
                              "valid_configurations": len(results),
                              "invalid_configurations": sum(row["category"] == category and row["status"] != "ok" for row in rows),
                              "train_images": len(train), "val_images": len(validation),
                              "val_good": sum(label == 0 for _, label, _ in validation)}
        print("SELECTED " + category + " " + json.dumps(results[0]), flush=True)
        del train, validation
    # This file is written before any Test data is loaded. Its digest is kept in
    # Test results so the final report can prove which configuration was frozen.
    write_json(OUT / "selection.json", {"protocol": current_protocol, "categories": selected, "test_used_for_selection": False})
    export_table(rows)


def export_table(rows):
    fields = ("category", "id", "origin", "balanced_auroc", "image_auroc", "pixel_auroc", "val_f1", "val_threshold", "fit_seconds", "score_ms", "params")
    with (OUT / "validation_trials.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for category in CATEGORIES:
            for row in sorted([r for r in rows if r["category"] == category and r["status"] == "ok"], key=rank_key):
                entry = {name: row[name] for name in fields}
                entry["params"] = json.dumps(row["params"], sort_keys=True)
                writer.writerow(entry)


def final_test():
    path = OUT / "selection.json"
    selection = json.loads(path.read_text("utf-8"))
    output = OUT / "test_results.json"
    selection_sha = sha(path)
    if output.exists():
        saved = json.loads(output.read_text("utf-8"))
        if saved["selection_sha256"] != selection_sha:
            raise RuntimeError("Selection changed after Test; refusing to reuse its results")
        print("Test results already saved; no rerun or reselection", flush=True)
        return
    if selection["protocol"] != protocol():
        raise RuntimeError("Frozen protocol/source changed before Test")
    # Lock selection before any Test sample can be read, even if evaluation later
    # crashes. A retry may only continue this same frozen experiment.
    marker = OUT / "test_started.json"
    if marker.exists():
        if json.loads(marker.read_text("utf-8"))["selection_sha256"] != selection_sha:
            raise RuntimeError("Selection changed after Test evaluation started")
    else:
        write_json(marker, {"selection_sha256": selection_sha})
    checkpoint = OUT / "test_results.partial.json"
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text("utf-8"))
        if report["selection_sha256"] != selection_sha:
            raise RuntimeError("Test checkpoint belongs to another selection")
    else:
        report = {"selection_sha256": selection_sha, "test_used_for_selection": False, "categories": {}}
    for category in CATEGORIES:
        category_report = report["categories"].setdefault(category, {})
        if all(label in category_report for label in ("incumbent", "winner")):
            continue
        train = train_samples(category)
        validation = list(load_split(category, "val"))
        # Only this function loads the team Test split, after all three winners freeze.
        test = list(load_split(category, "test"))
        for label in ("incumbent", "winner"):
            if label in category_report:
                continue
            candidate = selection["categories"][category][label]
            model = model_for(category, candidate["params"]).fit(train)
            val_maps = np.stack([model.score(image) for image, _, _ in validation])
            start = perf_counter()
            test_maps = np.stack([model.score(image) for image, _, _ in test])
            score_ms = (perf_counter() - start) * 1000 / len(test)
            metrics = evaluate(val_maps, [s[1] for s in validation], test_maps, [s[1] for s in test], [s[2] for s in test])
            if not np.isclose(metrics["threshold"], candidate["val_threshold"], rtol=1e-7, atol=1e-9):
                raise AssertionError("Frozen Val threshold did not reproduce")
            category_report[label] = {"params": candidate["params"], "test_images": len(test),
                                      "score_ms": score_ms, **metrics}
            np.savez_compressed(OUT / f"{category}_{label}_maps.npz", val_maps=val_maps, test_maps=test_maps)
            write_json(checkpoint, report)
            print(f"TEST {category} {label}: " + json.dumps(metrics), flush=True)
        report["categories"][category] = category_report
        del train, validation, test
    write_json(output, report)


def make_report():
    """Export the frozen results, without fitting or selecting any more models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selection = json.loads((OUT / "selection.json").read_text("utf-8"))
    test = json.loads((OUT / "test_results.json").read_text("utf-8"))
    if sha(OUT / "selection.json") != test["selection_sha256"]:
        raise AssertionError("Selection changed after Test")
    lines = ["ผลทดลอง Wavelet / Tile", "",
             "เลือกด้วยค่าเฉลี่ย Image AUROC และ Pixel AUROC บน Validation เท่านั้น",
             "Image score = max หลัง Gaussian sigma=4; Pixel AUROC ใช้คะแนนดิบทุกพิกเซล",
             "threshold เลือก max F1 บน Val แล้วตรึงสำหรับ Test",
             "Val F1 เป็นผลบนข้อมูลที่ใช้เลือก threshold จึงอาจสูงกว่าผลเมื่อเจอข้อมูลใหม่",
             "ค่าที่ดีที่สุดหมายถึงดีที่สุดในชุดที่ทดลอง ไม่ใช่ทุกค่าที่เป็นไปได้", ""]
    summary_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    fig.suptitle("Wavelet and Tile: validation selection and held-out test", fontsize=19)
    for column, category in enumerate(CATEGORIES):
        category_selection = selection["categories"][category]
        winner = category_selection["winner"]
        control = category_selection["incumbent"]
        novel = sum(row["category"] == category and row["status"] == "ok" and
                    row["origin"] not in ("incumbent_control", "original_control", "previously_declared") for row in get_rows())
        lines.extend([category.upper(),
                      f"Train={category_selection['train_images']}, Val={category_selection['val_images']}, "
                      f"Val good={category_selection['val_good']}",
                      f"ทดลองสำเร็จ {category_selection['valid_configurations']} ชุด (ชุดใหม่ {novel}); "
                      f"ไม่รองรับ {category_selection['invalid_configurations']} ชุด",
                      "ค่าที่เลือก: " + json.dumps(winner["params"], ensure_ascii=False),
                      f"Validation เดิม: Image={control['image_auroc']:.6f}, Pixel={control['pixel_auroc']:.6f}, "
                      f"Mean={control['balanced_auroc']:.6f}, F1={control['val_f1']:.6f}",
                      f"Validation ใหม่: Image={winner['image_auroc']:.6f}, Pixel={winner['pixel_auroc']:.6f}, "
                      f"Mean={winner['balanced_auroc']:.6f}, F1={winner['val_f1']:.6f}"])
        for row_index, split in enumerate(("val", "test")):
            ax = axes[row_index, column]
            data = []
            for label in ("incumbent", "winner"):
                metrics = category_selection[label] if split == "val" else test["categories"][category][label]
                scores = [metrics["image_auroc"], metrics["pixel_auroc"]]
                data.append(scores)
                summary_rows.append({"category": category, "split": split, "model": label,
                                     "image_auroc": scores[0], "pixel_auroc": scores[1],
                                     "mean_auroc": sum(scores) / 2,
                                     "f1": metrics["val_f1"] if split == "val" else metrics["f1"]})
            x = np.arange(2)
            for offset, values, color, label in ((-0.19, data[0], "#9ca3af", "Previous default"),
                                                  (0.19, data[1], "#6366f1", "Val-selected")):
                bars = ax.bar(x + offset, values, width=0.36, color=color, label=label)
                ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
            ax.set(title=f"{category.capitalize()} / {split.capitalize()}", xticks=x,
                   xticklabels=("Image AUROC", "Pixel AUROC"), ylim=(0, 1.08))
            ax.spines[["top", "right"]].set_visible(False)
            if column == 0:
                ax.set_ylabel("AUROC")
            if row_index == 0 and column == 2:
                ax.legend(loc="lower left", fontsize=9)
        for label in ("incumbent", "winner"):
            metrics = test["categories"][category][label]
            lines.append(f"Test {label}: Image={metrics['image_auroc']:.6f}, Pixel={metrics['pixel_auroc']:.6f}, "
                         f"F1={metrics['f1']:.6f}, threshold={metrics['threshold']:.6g}, "
                         f"confusion matrix [TN FP; FN TP]={metrics['confusion_matrix']}")
        lines.append("")
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)
    (OUT / "report_th.txt").write_text("\n".join(lines), encoding="utf-8")
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    write_json(OUT / "summary.json", {"selection": selection, "test": test})
    print("REPORT " + str(OUT / "report_th.txt"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "test", "report"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.stage == "search":
        search()
    elif args.stage == "test":
        final_test()
    else:
        make_report()


if __name__ == "__main__":
    main()
