"""Export Tile images matching the supplied slide and the selected preset.

Feature maps are computed from one fixed Validation image. Anomaly maps come
from the frozen experiment cache for that same image and configuration.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw

from scripts.build_slide_images import enlarged, example, feature_image, font, gray_image, heat_image
from src.data import load_split
from src.methods.tile import Tile
from src.methods.texture_presets import get_texture_params
from src.preprocess import flatten_illumination, to_gray_float

OUT = ROOT / "results/tile_slide_images"
CACHE = ROOT / "results/tuning_wavelet_tile"
EXAMPLE = "tile/test/crack/003.png"


def preview(panels, title, subtitle, caption):
    canvas = Image.new("RGB", (2520, 820), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((36, 24, 2484, 34), fill="#4964e9")
    draw.text((44, 58), title, fill="#222222", font=font(43, True))
    draw.text((44, 118), subtitle, fill="#555555", font=font(28))
    size = 400
    step = 510 if len(panels) == 5 else 650
    for index, (image, label, detail) in enumerate(panels):
        x = 44 + index * step
        draw.text((x, 178), f"{index + 1:02d}  {label}", fill="#222222", font=font(27, True))
        draw.text((x, 219), detail, fill="#555555", font=font(25))
        canvas.paste(image.convert("RGB").resize((size, size), Image.Resampling.NEAREST), (x, 270))
    draw.text((44, 710), caption, fill="#444444", font=font(27))
    draw.text((44, 768), "MVTec AD Validation example. Good Train statistics. Continuous scores; no threshold or score smoothing.",
              fill="#666666", font=font(23))
    return canvas


def export(label, params, rgb, raw_map, score_source):
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    model = Tile(**params)
    features = model._features(rgb)
    assert features.shape == (256, 256, 2)
    assert raw_map.shape == (256, 256) and raw_map.dtype == np.float32
    assert np.isfinite(raw_map).all() and (raw_map >= 0).all()
    vmax = max(float(np.percentile(raw_map, 99.5)), 1e-12)
    input_image = enlarged(gray_image(to_gray_float(rgb)))
    local_mean = enlarged(feature_image(features[..., 0]))
    local_std = enlarged(feature_image(features[..., 1]))
    anomaly = enlarged(heat_image(raw_map, vmax))
    width = model.local_window
    input_image.save(folder / "01_input.png")
    if model.flatten:
        flattened = enlarged(feature_image(flatten_illumination(rgb, sigma=model.sigma)))
        flattened.save(folder / "02_flattened.png")
        local_mean.save(folder / "03_local_mean_15.png")
        local_std.save(folder / "04_local_std_15.png")
        anomaly.save(folder / "05_anomaly_map.png")
        panels = [(input_image, "Input image", "256 x 256 grayscale"),
                  (flattened, "Flatten illumination", "Gaussian sigma = 25"),
                  (local_mean, "Local mean", "15 x 15 window"),
                  (local_std, "Local std", "15 x 15 window"),
                  (anomaly, "Anomaly map", "256 x 256 float32 scores")]
        sheet = preview(panels, "Tile: images matching the supplied slide", "15 x 15 local window, illumination flattening enabled",
                        "Local mean and local std are parallel features. Compare both with normal Train statistics, then average deviations.")
    else:
        local_mean.save(folder / "02_local_mean_29.png")
        local_std.save(folder / "03_local_std_29.png")
        anomaly.save(folder / "04_anomaly_map.png")
        panels = [(input_image, "Input image", "256 x 256 grayscale"),
                  (local_mean, "Local mean", "29 x 29 window"),
                  (local_std, "Local std", "29 x 29 window"),
                  (anomaly, "Anomaly map", "256 x 256 float32 scores")]
        sheet = preview(panels, "Tile: images for the selected configuration", "29 x 29 local window, illumination flattening disabled",
                        "Compute local mean and local std in parallel directly from grayscale. Compare with Train statistics and average deviations.")
    sheet.save(folder / "preview.png")
    np.save(folder / "anomaly_raw_256.npy", raw_map)
    np.savez_compressed(folder / "features_raw_256.npz", local_mean=features[..., 0], local_std=features[..., 1])
    info = {"source_image": EXAMPLE, "split": "val", "params": params,
            "input_size": [256, 256], "png_size": [1024, 1024], "feature_count": 2,
            "feature_display": "Separate 1st/99th percentile grayscale display ranges; no change to model inputs or scoring",
            "anomaly_display_range": [0, vmax],
            "anomaly_display": "Inferno, 99.5th percentile of this example for display only; raw scores in NPY",
            "anomaly_source": score_source,
            "note": "Image enlargement adds no new detail. Means and stds are parallel features, not sequential transforms."}
    (folder / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Exported {label}: window={width}, flatten={model.flatten}", flush=True)


def main():
    manifest_path = ROOT / "splits/mvtec_ad_seed42.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    selection_path = CACHE / "selection.json"
    if selection_path.exists():
        selected = json.loads(selection_path.read_text("utf-8"))
    else:
        archive = ROOT / "experiments/wavelet_tile_tuning/summary.json"
        selected = json.loads(archive.read_text("utf-8"))["selection"]
    protocol = selected["protocol"]
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == protocol["manifest_sha256"]
    for filename in ("src/data.py", "src/preprocess.py", "src/methods/tile.py"):
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == protocol["source_sha256"][filename]
    entries = manifest["categories"]["tile"]["val"]
    index = next(i for i, entry in enumerate(entries) if entry["image"] == EXAMPLE)
    rgb, _ = example("tile")
    records = selected["categories"]["tile"]
    assert records["incumbent"]["params"]["local_window"] == 15
    assert records["incumbent"]["params"]["flatten"] is True
    assert records["winner"]["params"] == get_texture_params("tile")
    OUT.mkdir(parents=True, exist_ok=True)
    train = None
    for label, record in (("matching_slide_15x15", "incumbent"), ("selected_29x29", "winner")):
        params = records[record]["params"]
        cache_path = CACHE / f"tile_{record}_maps.npz"
        if cache_path.exists():
            with np.load(cache_path) as cached:
                assert len(cached["val_maps"]) == len(entries)
                raw = cached["val_maps"][index].copy()
            score_source = f"Frozen {record} Validation map cache, same image and parameters"
        else:
            # A fresh checkout has the published parameters but not ignored NPY
            # files. Rebuild this Validation figure from good Train only.
            if train is None:
                samples = list(load_split("tile", "train"))
                if not samples or any(label != 0 for _, label, _ in samples):
                    raise ValueError("Expected nonempty good Train only")
                train = [image for image, _, _ in samples]
            raw = Tile(**params).fit(train).score(rgb)
            score_source = f"Recomputed from good Train using frozen {record} parameters, Validation example only"
        export(label, params, rgb, raw, score_source)
    instructions = """ภาพ Tile สำหรับวางในสไลด์

matching_slide_15x15: รูป 5 ชิ้นตรงกับสไลด์ที่แนบ
01 input -> 02 flatten -> 03 local mean และ 04 local std (คำนวณขนานกัน) -> 05 anomaly map
ใช้หน้าต่าง 15x15 และ Gaussian sigma=25 เป็นชุดเดิม ไม่ใช่ preset ล่าสุด

selected_29x29: ชุดที่เลือกจากการทดลองล่าสุด แนะนำหากนำเสนอผลใหม่
01 input -> 02 local mean และ 03 local std (คำนวณขนานกัน) -> 04 anomaly map
ใช้หน้าต่าง 29x29 และ flatten=False จึงไม่มีภาพขั้น flatten
เปลี่ยนข้อความ 15x15 เป็น 29x29 และนำขั้น Flatten illumination ออก
Subtitle ที่ใช้ได้: Detect local brightness and texture deviations using normal Train statistics
ขั้นตอนที่ใช้ได้:
1. Convert RGB to grayscale (256x256).
2. Compute local mean and std in each 29x29 neighborhood.
3. Standardize both deviations against good Train statistics.
4. Average feature deviations to obtain a continuous 256x256 anomaly map.

ทั้งสองชุดเป็นภาพ MVTec AD จริง ภาพต้นทาง tile/test/crack/003.png อยู่ใน Validation ตาม manifest
Input, local features และ anomaly map ของแต่ละชุดเป็นภาพเดียวกันและพารามิเตอร์เดียวกัน
Anomaly map นำจากผลที่บันทึกในการทดลองที่ตรึงค่าไว้แล้ว ไม่ได้วาดหรือจำลองขึ้น
เปลี่ยน footer เดิมที่เขียน Illustrative synthetic example เป็น
MVTec AD Validation example. Continuous model scores.

PNG แยกชิ้นขนาด 1024x1024 ขยายจากข้อมูล 256x256 ไม่ได้เพิ่มรายละเอียดใหม่
รูปคุณลักษณะปรับ contrast แยกรูปเพื่อให้มองเห็นชัด เป็นการแสดงผลเท่านั้น
สี anomaly map ปรับตาม percentile 99.5 ของตัวอย่าง เพื่อแสดงรายละเอียด
ไม่ใช่ threshold ไม่มีการ smoothing คะแนน และไม่ใช้ภาพนี้ปรับโมเดลเพิ่ม
ข้อมูลดิบและช่วงสีอยู่ใน NPY/NPZ และ metadata.json ของแต่ละชุด
"""
    (OUT / "READ_ME.txt").write_text(instructions, encoding="utf-8")
    archive_path = OUT / "tile_slide_images.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in ("matching_slide_15x15", "selected_29x29"):
            for file in sorted((OUT / folder).iterdir()):
                archive.write(file, file.relative_to(OUT))
        archive.write(OUT / "READ_ME.txt", "READ_ME.txt")
    print(archive_path, flush=True)


if __name__ == "__main__":
    main()
