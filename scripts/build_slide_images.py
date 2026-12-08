"""Export reference figures for the earlier Haar and 15x15 Tile settings.

Run from the repository root with NumPy, OpenCV, PyWavelets, Matplotlib and
Pillow installed. Only good Train images calibrate the methods; examples are
fixed validation samples, never selected by model score. No Test evaluation.
"""

from __future__ import annotations

import json
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "slide_assets"
sys.path.insert(0, str(ROOT))
import cv2
import matplotlib
from matplotlib import font_manager
import numpy as np
import pywt
from PIL import Image, ImageDraw, ImageFont

from src.data import load_split
from src.methods.tile import Tile
from src.methods.wavelet import Wavelet
from src.preprocess import flatten_illumination, to_gray_float

BG = "#212121"
FG = "#eeeeee"
MUTED = "#bdbdbd"
ACCENT = "#818cf8"
CMAP = matplotlib.colormaps["inferno"]
MANIFEST = json.loads((ROOT / "splits/mvtec_ad_seed42.json").read_text("utf-8"))
DATA = ROOT / MANIFEST["dataset_root"]
EXAMPLES = {
    "wood": "wood/test/scratch/000.png",
    "leather": "leather/test/cut/004.png",
    "tile": "tile/test/crack/003.png",
}


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False):
    family = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(family), size)


def gray_image(values, lo=0.0, hi=1.0):
    array = np.clip((values - lo) / max(hi - lo, 1e-12), 0, 1)
    return Image.fromarray(np.rint(255 * array).astype(np.uint8))


def feature_image(values):
    lo, hi = np.percentile(values, [1, 99])
    return gray_image(values, float(lo), float(hi))


def heat_image(values, vmax):
    rgb = CMAP(np.clip(values / max(vmax, 1e-12), 0, 1), bytes=True)[..., :3]
    return Image.fromarray(rgb)


def enlarged(image, size=1024):
    return image.resize((size, size), Image.Resampling.NEAREST)


def save(image, path):
    image.save(path)
    return image


def example(category):
    path = EXAMPLES[category]
    sample = next((s for s in MANIFEST["categories"][category]["val"] if s["image"] == path), None)
    if sample is None:
        raise ValueError(f"Example must belong to validation: {path}")
    image = cv2.imdecode(np.frombuffer((DATA / path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mask = cv2.imdecode(np.frombuffer((DATA / sample["mask"]).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    return image, mask


def dwt_mosaic(coeffs, suppressed=()):
    """Pack actual coefficients, applying a separate display scale per subband.

    Top-right=V, bottom-left=H and bottom-right=D, matching coeffs_to_array.
    Suppressed bands are black, while retained signed bands are centered gray.
    """
    display = [np.zeros_like(coeffs[0]) if suppressed else np.asarray(feature_image(coeffs[0])) / 255]
    for index, bands in enumerate(coeffs[1:]):
        shown = []
        for name, detail in zip(("h", "v", "d"), bands):
            if suppressed and name == suppressed[index]:
                shown.append(np.zeros_like(detail))
            else:
                limit = max(float(np.percentile(np.abs(detail), 99)), 1e-12)
                shown.append(np.clip(0.5 + detail / (2 * limit), 0, 1))
        display.append(tuple(shown))
    array, _ = pywt.coeffs_to_array(display)
    result = enlarged(gray_image(array)).convert("RGB")
    draw = ImageDraw.Draw(result)
    # Mark true band boundaries and show labels only where they remain readable.
    for index, bands in enumerate(coeffs[1:]):
        level = len(coeffs) - 1 - index
        side = round(bands[0].shape[0] * result.height / array.shape[0])
        draw.line([(side, 0), (side, 2 * side)], fill=ACCENT, width=2)
        draw.line([(0, side), (2 * side, side)], fill=ACCENT, width=2)
        for name, x, y in (("V", side + 6, 5), ("H", 6, side + 5), ("D", side + 6, side + 5)):
            if side >= 128:
                label = f"{name}{level}"
                box = draw.textbbox((x, y), label, font=font(23, True))
                draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 3, box[3] + 2), fill="#212121")
                draw.text((x, y), label, fill=FG, font=font(23, True))
    return result


def band_grid(coeffs, title, mode="detail", model=None):
    rows = len(coeffs) - 1
    panel = 250
    result = Image.new("RGB", (3 * panel + 80, rows * (panel + 60) + 100), BG)
    draw = ImageDraw.Draw(result)
    draw.text((24, 18), title, fill=FG, font=font(26, True))
    for scale, bands in enumerate(coeffs[1:]):
        level = rows - scale
        for band, (name, values) in enumerate(zip(("H", "V", "D"), bands)):
            if mode == "detail":
                limit = max(float(np.percentile(np.abs(values), 99)), 1e-12)
                img = gray_image(values, -limit, limit)
            else:
                values = model._energy(values)
                img = heat_image(values, float(np.percentile(values, 99)))
            x, y = 24 + band * (panel + 16), 80 + scale * (panel + 60)
            result.paste(enlarged(img, panel).convert("RGB"), (x, y))
            draw.text((x, y + panel + 8), f"{name}{level}", fill=FG, font=font(24, True))
    return result


def strip(category, panels, metadata):
    width, height, size = 2240, 860, 480
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((44, 34, width - 44, 42), fill="#6366f1")
    title = {"wood": "Wavelet reconstruction on wood", "leather": "Wavelet energy deviation on leather", "tile": "Local statistics on tile"}[category]
    draw.text((44, 66), title, fill=FG, font=font(44, True))
    draw.text((44, 125), metadata["caption"], fill=MUTED, font=font(27))
    xs = [44, 596, 1148, 1700]
    for index, ((picture, label, subtitle), x) in enumerate(zip(panels, xs)):
        image.paste(picture.convert("RGB").resize((size, size), Image.Resampling.NEAREST), (x, 210))
        draw.text((x, 716), f"{index + 1:02d}  {label}", fill=FG, font=font(29, True))
        draw.text((x, 760), subtitle, fill=MUTED, font=font(23))
        if index < 3:
            ay = 450
            draw.line((x + 496, ay, x + 534, ay), fill=MUTED, width=3)
            draw.line((x + 522, ay - 11, x + 534, ay, x + 522, ay + 11), fill=MUTED, width=3)
    draw.text((44, 820), "MVTec AD validation. Good Train only for fitting. Per-example score display range, no threshold.", fill=MUTED, font=font(21))
    return image


def export_category(category):
    folder = OUT / category
    folder.mkdir(parents=True, exist_ok=True)
    rgb, mask = example(category)
    gray = to_gray_float(rgb)
    train = [image for image, label, _ in load_split(category, "train") if label == 0]
    model = (Tile(local_window=15, flatten=True) if category == "tile" else
             Wavelet(category=category, wavelet="haar", level=4 if category == "wood" else 2))
    model.fit(train)
    raw = model.score(rgb)
    assert raw.shape == (256, 256) and raw.dtype == np.float32
    assert np.isfinite(raw).all() and (raw >= 0).all()
    # Keep a fixed Train scale and a wider presentation scale to avoid saturation.
    # This affects colors only; fit and raw scores never use validation statistics.
    train_vmax = max(float(np.percentile(np.stack([model.score(i) for i in train[:8]]), 99.5)), 1e-12)
    display_vmax = max(train_vmax, float(np.percentile(raw, 99.5)))
    np.save(folder / "anomaly_raw_256.npy", raw)
    raw_input = gray_image(gray)
    raw_input.save(folder / "input_gray_256.png")
    inp = save(enlarged(raw_input).convert("RGB"), folder / "01_input_gray.png")
    save(enlarged(Image.fromarray(rgb)), folder / "input_rgb.png")
    heat = save(enlarged(heat_image(raw, display_vmax)), folder / "04_anomaly_map.png")
    save(enlarged(heat_image(raw, train_vmax)), folder / "04_anomaly_map_train_scale.png")
    legend = Image.new("RGB", (1024, 160), BG)
    legend.paste(heat_image(np.linspace(0, display_vmax, 944)[None, :].repeat(42, axis=0), display_vmax), (40, 20))
    ld = ImageDraw.Draw(legend)
    ld.text((40, 78), "0", fill=FG, font=font(28))
    ld.text((450, 78), "Anomaly score", fill=FG, font=font(28))
    ld.text((790, 78), f"{display_vmax:.4g}", fill=FG, font=font(28))
    save(legend, folder / "score_colorbar.png")
    save(enlarged(gray_image(mask)), folder / "ground_truth_mask.png")
    # Ground-truth boundary is a reference annotation, never used to compute score.
    contour_image = rgb.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_image, contours, -1, (76, 255, 134), 1)
    save(enlarged(Image.fromarray(contour_image)), folder / "ground_truth_outline.png")
    info = {
        "category": category,
        "source_image": EXAMPLES[category],
        "split": "val",
        "training_images": len(train),
        "variant": model.variant,
        "display_score_range": [0, display_vmax],
        "display_scale_source": "Maximum of first 8 Train score p99.5 and this validation example score p99.5; display only, not model calibration",
        "train_only_display_range": [0, train_vmax],
        "display_note": "PNG clips scores at this fixed display maximum. NPY preserves raw scores. PNGs enlarge 256x256 data, without adding detail.",
        "ground_truth_note": "Masks and green outlines are annotations, not model predictions or processing steps.",
        "threshold": None,
    }
    if category == "tile":
        flattened = flatten_illumination(rgb, sigma=model.sigma)
        flat = save(enlarged(feature_image(flattened)).convert("RGB"), folder / "02_flattened.png")
        features = model._features(rgb)
        mean = save(enlarged(feature_image(features[..., 0])).convert("RGB"), folder / "03_local_mean.png")
        std = save(enlarged(feature_image(features[..., 1])).convert("RGB"), folder / "03_local_std.png")
        feature_pair = Image.new("RGB", (2080, 1120), BG)
        feature_pair.paste(mean, (0, 0))
        feature_pair.paste(std, (1056, 0))
        drawer = ImageDraw.Draw(feature_pair)
        drawer.text((12, 1044), "Local mean", fill=FG, font=font(38, True))
        drawer.text((1068, 1044), "Local standard deviation", fill=FG, font=font(38, True))
        save(feature_pair, folder / "03_local_features_pair.png")
        info.update({"local_window": model.local_window, "sigma": model.sigma,
                     "caption": "15 x 15 local window. Illumination flattening sigma = 25. Crack example."})
        panels = [(inp, "Grayscale input", "256 x 256"), (flat, "Flatten illumination", "Remove slowly varying lighting"),
                  (std, "Local texture", "Local std, 15 x 15 window"), (heat, "Anomaly map", "Mean deviation of mean and std")]
        info["feature_display_note"] = "Flattened/local-feature PNGs use separate 1st/99th percentile contrast stretches for display only. Both mean and std contribute to the score."
    else:
        coefficients = model._decompose(rgb)
        dwt = save(dwt_mosaic(coefficients), folder / "02_haar_dwt.png")
        save(band_grid(coefficients, "Haar detail coefficients"), folder / "detail_bands.png")
        info.update({"wavelet": "haar", "level": model.level, "grain_bands_coarse_to_fine": model.grain_bands_,
                     "dwt_display_note": "Each signed subband uses its own symmetric display range at the 99th percentile of absolute coefficients. LL uses a contrast stretch. These are visualizations of real coefficients, not input to scoring. Packed layout: top-right=V, bottom-left=H, bottom-right=D."})
        if category == "wood":
            proc = save(dwt_mosaic(coefficients, model.grain_bands_), folder / "03_suppressed_dwt.png")
            info["caption"] = f"Haar, 4 levels. Suppress LL and learned grain bands {', '.join(str(g) for g in model.grain_bands_)}. Scratch example."
            panels = [(inp, "Grayscale input", "256 x 256"), (dwt, "Haar DWT", "4 levels of detail"),
                      (proc, "Suppress grain bands", "Black = discarded coefficients"), (heat, "Anomaly map", "Absolute inverse DWT residual")]
        else:
            proc = save(band_grid(coefficients, "Local energy in each detail band", "energy", model), folder / "03_local_energy.png")
            info["energy_window"] = model.energy_window
            info["energy_display_note"] = "Each energy panel has its own 99th-percentile color maximum. Use labels for band identification, not absolute comparisons between panels."
            info["caption"] = "Haar, 2 levels. 5 x 5 local energy window. Cut example."
            # Use one square energy panel in the strip; provide the full grid separately.
            energy = model._energy(coefficients[1][0])
            representative = enlarged(heat_image(energy, float(np.percentile(energy, 99))))
            save(representative, folder / "03_h2_local_energy.png")
            panels = [(inp, "Grayscale input", "256 x 256"), (dwt, "Haar DWT", "2 levels of detail"),
                      (representative, "Local energy example", "H2 shown; score uses all 6 bands"), (heat, "Anomaly map", "Average standardized energy deviation")]
    save(strip(category, panels, info), folder / "pipeline.png")
    (folder / "metadata.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {category}: {len(train)} Train images, display vmax={display_vmax:.6g}", flush=True)
    return info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = [export_category(category) for category in EXAMPLES]
    sheet = Image.new("RGB", (2240, 3 * 860), BG)
    for row, category in enumerate(EXAMPLES):
        with Image.open(OUT / category / "pipeline.png") as img:
            sheet.paste(img, (0, row * 860))
    sheet.save(OUT / "all_pipelines.png")
    preview = sheet.resize((1120, 1290), Image.Resampling.LANCZOS)
    preview.save(OUT / "preview.png")
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    guide = """รูปสำหรับสไลด์ Wavelet และ Tile

แต่ละหมวดมี pipeline.png สำหรับใช้เป็นภาพรวม และ PNG แยกชิ้นสำหรับวางในสไลด์
ภาพมาจาก MVTec AD Validation ตาม manifest seed 42 ของโปรเจกต์
คำนวณใหม่ด้วย Wavelet(wood): Haar 4 ระดับ, Wavelet(leather): Haar 2 ระดับ,
energy_window=5 และ Tile(): local_window=15, flatten=True, sigma=25
ใช้ variant=baseline และเฉพาะภาพปกติ Train สำหรับ fit ทุกหมวด

ภาพที่ควรวางตามสไลด์ตัวอย่าง:
Wood: 01_input_gray.png -> 02_haar_dwt.png -> กล่องข้อความ Suppress grain + IDWT
      -> 04_anomaly_map.png
Leather: 01_input_gray.png -> 02_haar_dwt.png -> กล่องข้อความ Local energy deviation
         -> 04_anomaly_map.png
Tile: 01_input_gray.png -> 02_flattened.png -> 03_local_features_pair.png
      -> 04_anomaly_map.png
ลูกศรด้านบนบอกลำดับการวางรูป ภาพ local features และ energy เป็นภาพอธิบายขั้นตอน
ไม่ใช่ไฟล์ภาพที่ถูกป้อนต่อเข้าโมเดล

ภาพเป็นข้อมูลจริงจากตัวอย่างที่กำหนดไว้ล่วงหน้า ไม่ใช่กราฟิกจำลอง
ภาพและผลลัพธ์ของแต่ละหมวดมาจากตัวอย่างเดียวกัน
input_gray_256.png เก็บอินพุตขนาดจริง ส่วนภาพสำหรับสไลด์ขยายเป็น 1024 x 1024
การขยายไม่ได้เพิ่มรายละเอียดใหม่ ส่วน anomaly_raw_256.npy เก็บคะแนนดิบ
สี inferno: มืด=คะแนนต่ำ เหลืองสว่าง=คะแนนสูง
ไม่มี threshold และไม่มีการ smoothing แผนที่คะแนนหลัง score()
ช่วงสีใน 04_anomaly_map.png และ pipeline ขยายถึง percentile 99.5 ของภาพตัวอย่าง
หากค่านั้นสูงกว่า percentile 99.5 ของ 8 ภาพ Train แรก เพื่อให้เห็นรายละเอียดสี
นี่เป็นการปรับช่วงสีแสดงผลเท่านั้น ไม่ได้เปลี่ยนคะแนนหรือใช้ Val ในการ fit
score_colorbar.png เป็นแถบสีพร้อมค่าคะแนนสำหรับภาพหลัก
04_anomaly_map_train_scale.png ใช้ช่วงสีจาก 8 ภาพ Train แรกอย่างเดียวเพื่อเทียบ
ค่าที่เกินช่วงสีจะอิ่มสีใน PNG เท่านั้น ไม่ได้ตัดค่าใน NPY
สเกลคะแนนต่างกันระหว่างหมวด จึงไม่ควรเทียบความสว่างข้ามหมวดเป็นคะแนนเดียวกัน

Haar DWT แสดงค่าสัมประสิทธิ์จริง ปรับความเข้มแยกแบนด์เพื่อให้เห็นรายละเอียด
ตำแหน่งภาพแบบ packed: ขวาบน=V, ซ้ายล่าง=H, ขวาล่าง=D
03_suppressed_dwt.png ของ wood ใช้สีดำแสดง LL/แบนด์ที่ถูกตั้งเป็นศูนย์
detail_bands.png แสดงรายละเอียดทุกแบนด์พร้อมชื่อ
03_local_energy.png ของ leather แสดงพลังงานครบ 6 แบนด์ ปรับช่วงสีแยกแบนด์
pipeline ของ leather แสดง H2 เป็นตัวอย่าง แต่สูตรคะแนนใช้ครบทุกแบนด์
ภาพ flattened/local mean/local std ของ Tile ปรับ contrast เพื่อแสดงผลเท่านั้น

ground_truth_mask.png และ ground_truth_outline.png เป็นตำแหน่งรอยเสียที่คนระบุ
ใช้เปรียบเทียบผลได้ แต่ไม่ใช่ผลทำนาย และไม่ได้ใช้คำนวณ anomaly map
นี่เป็นรูปอธิบายขั้นตอนจาก Validation ไม่ใช่ผลประเมินประสิทธิภาพชุด Test
รายละเอียดภาพต้นทาง พารามิเตอร์ และสเกลสีอยู่ใน metadata.json ของแต่ละหมวด

สร้างซ้ำด้วย scripts/build_slide_images.py จากรากโปรเจกต์
"""
    (OUT / "READ_ME.txt").write_text(guide, encoding="utf-8")
    archive = OUT / "slide_images.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for category in EXAMPLES:
            for path in sorted((OUT / category).iterdir()):
                package.write(path, path.relative_to(OUT))
        for name in ("all_pipelines.png", "preview.png", "manifest.json", "READ_ME.txt"):
            package.write(OUT / name, name)
    print(f"Ready: {archive}", flush=True)


if __name__ == "__main__":
    main()
