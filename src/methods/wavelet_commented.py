# คู่มืออ่านโค้ด Wavelet ภาษาไทย — สำเนาจาก src/methods/wavelet.py
# เพิ่มเฉพาะคอมเมนต์ คำสั่งและสูตรคำนวณเหมือนต้นฉบับทุกประการ
# ใช้อ่านประกอบหรือ import จากรากโปรเจกต์ โดยไม่ต้องแก้ run.py
# สำเนานี้จะไม่อัปเดตตามต้นฉบับโดยอัตโนมัติเมื่อแก้ไขโค้ดในอนาคต
#
# ภาพรวม
#   ภาพปกติใน Train -> fit() เก็บสถิติลักษณะพื้นผิวปกติ
#   ภาพที่ต้องการตรวจ -> score() -> แผนที่คะแนน 256 x 256
#   wood: คะแนนสูงเมื่อมีรายละเอียดเหลือมากหลังตัดภาพหยาบและกดลายพื้นหลัง
#   leather: คะแนนสูงเมื่อพลังงานเฉพาะบริเวณต่างจากสถิติพื้นผิวปกติมาก
#   คะแนนไม่ใช่ความน่าจะเป็น และยังไม่ใช่ mask ที่แบ่งดี/เสียเป็น 0/1
#   smoothing, threshold และ morphology เป็นขั้นตอนภายนอกเมธอดนี้
#
# พื้นฐาน DWT สองมิติ
#   แต่ละระดับแยกภาพเป็นส่วนภาพหยาบ A และรายละเอียด H, V, D
#   A ใช้ low-pass ทั้งสองแกน รายละเอียดใช้ high-pass อย่างน้อยหนึ่งแกน
#   จากนั้นนำ A ไปแยกซ้ำ เพื่อมองโครงสร้างหลายขนาดในภาพเดียวกัน
#   Haar ใช้ค่าเฉลี่ยและผลต่างของตัวอย่างข้างเคียงเป็นแนวคิดพื้นฐาน
#   รายละเอียดจึงตอบสนองต่อการเปลี่ยนแปลงความเข้ม เช่น ขอบและลายพื้นผิว
#   ตามแกนเริ่มต้นของ PyWavelets: H ใช้ high-pass แกน 0,
#   V ใช้ high-pass แกน 1, D ใช้ high-pass ทั้งสองแกน
#   ชื่อแบนด์จึงไม่ใช่ชื่อทิศของลายไม้หรือรอยเสียโดยตรง
#
# ตัวอย่าง Haar, level=2, ภาพ 256 x 256 และไม่เพิ่ม padding:
#   wavedec2 คืน [A2, (H2, V2, D2), (H1, V1, D1)]
#   A2 และรายละเอียดระดับ 2 มีขนาด 64 x 64; ระดับ 1 มีขนาด 128 x 128
#   scale=0 จึงเป็นรายละเอียดระดับหยาบที่สุด ไม่ใช่ละเอียดที่สุด
#   ฟิลเตอร์ชนิดอื่นและการขยายขอบอาจให้ขนาดสัมประสิทธิ์ต่างจากตัวอย่างนี้
#
# ตัวอย่างการใช้ในโค้ดที่รันจากรากโปรเจกต์:
#   from src.methods.wavelet_commented import Wavelet, Method, for_category
#   model = Wavelet(category="wood")       # ค่าเริ่มต้น level=4
#   model.fit(good_train_images)            # iterable ของภาพปกติเท่านั้น
#   anomaly_map = model.score(test_image)   # ndarray float32 ขนาด 256 x 256
#   leather_model = Wavelet(category="leather")  # ค่าเริ่มต้น level=2
#   robust_model = Method(category="wood", variant="robust")
#
# จุดที่ควรจำ
#   Method() ใช้ level=2; Wavelet(category="wood") ใช้ level=4
#   baseline คือวิธีเริ่มต้น; robust เป็นวิธีทดลอง ไม่ได้ยืนยันว่าดีกว่าเสมอ
#   wood สร้างภาพกลับจากแบนด์รายละเอียดที่เหลือหลังการกดลาย
#   leather เก็บทุกแบนด์รายละเอียด แล้ววัดความต่างของพลังงานเฉพาะบริเวณ
#   รอยเสียที่อยู่ในแบนด์ลายไม้ที่ baseline กดทิ้งอาจอ่อนลงด้วย
#   fit() ต้องใช้ good Train เท่านั้น ผู้เรียกต้องเลือกภาพให้ถูกต้องเอง
#   โค้ดไม่ตรวจ label จึงไม่ควรส่งภาพเสียหรือ Val/Test เข้ามาใน fit()
#   สถานะการทดลองและเอกสารอ้างอิงใน docstring ด้านล่างคัดลอกจากต้นฉบับ
#   ไม่ใช่ผลประเมินใหม่จากการเพิ่มคอมเมนต์ในไฟล์นี้

"""Wood reconstruction and Leather energy deviations.

Good Train images determine the dominant grain band at each scale. Suppress
those bands and the approximation, then reconstruct the off-grain residual.
Leather instead measures local energy deviations across all detail bands.
Input: 256x256 RGB or gray, uint8 or preprocessed float. Output: continuous
256x256 float32 scores. Smoothing, thresholds and morphology stay downstream.
Wavelet(category='wood') selects Haar/level-4 from fixed-split Val diagnostics;
Wavelet(category='leather') retains level 2. Method() preserves the original
Haar/level-2 baseline. for_category() remains a compatible factory.
Shared-evaluator confirmation and final Test are pending.
variant='baseline' preserves the original scoring rule. 'robust' is an
experimental adaptation: log-energy median/MAD calibration and soft, locally
adaptive grain suppression. It is not a reproduction of a published algorithm.

References: Tsai & Hsiao (2001), doi:10.1016/S0031-3203(00)00071-6
(selective reconstruction); Vaideliene & Valantinas (2016), doi:10.5566/ias.1561
(normal-only wavelet statistics); Sobral (2005), doi:10.1007/11492542_83,
Section 3.2 (energy-filter background; his proposed method uses signed responses
and labelled defects); Rousseeuw & Croux (1993), doi:10.1080/01621459.1993.10476408
(MAD scale, not evidence of performance on MVTec).
Navarro et al. (2016), doi:10.3390/s16081178, discusses decomposition/selection
trade-offs; our fixed Val-selected depth does not implement their entropy rule.
"""
# OpenCV ใช้เฉลี่ยพลังงานในหน้าต่างและขยายแผนที่กลับสู่ขนาดภาพ
# NumPy ใช้จัดการอาร์เรย์และคำนวณสถิติ; PyWavelets ใช้แยก DWT/สร้างภาพกลับ
import cv2
import numpy as np
import pywt

# helper แปลง RGB เป็นเทา และแปลง uint8 เป็น float32 ด้วยการหาร 255
# float ที่ส่งเข้ามาไม่ถูกหาร 255 ซ้ำและไม่ถูกตัดช่วงให้อยู่ใน [0,1]
# จึงรับภาพ float ที่ผ่าน preprocessing แล้วมีค่าติดลบได้
from src.preprocess import to_gray_float


# คลาสหลักรวมสูตร wood/leather และ variant baseline/robust ไว้ด้วยกัน
# fit เรียนรู้สถิติหนึ่งรอบ แล้ว score ใช้สถิติเดิมตรวจภาพได้หลายภาพ
class Method:
    """Wood reconstructs off-grain details; Leather compares all local energies.

    wavelet / level: DWT basis and depth (Haar, 2 initially).
    energy_window: odd local energy window in subband pixels.
    dominance_ratio: strongest band must exceed the next by this factor.
    eps: minimum energy scale, including for constant normal images.
    variant: original 'baseline' or experimental 'robust'.
    grain_consistency: fraction of Train images agreeing on a dominant band.
    grain_weight: minimum retained grain amplitude in the robust variant.
    grain_z: robust log-energy deviation at which grain suppression relaxes.
    robust_floor: minimum log-energy MAD scale (dimensionless).
    padding: optional reflective image margin, a multiple of 2**level.
    scale_weights: reconstruction/energy weights, coarsest to finest.
    """

    # พารามิเตอร์:
    # category: เลือกสูตรตามพื้นผิว; wavelet: ชื่อฐาน เช่น haar หรือ db4
    # level: จำนวนครั้งที่แยก A ต่อ ยิ่งมากยิ่งมีรายละเอียดระดับหยาบเพิ่ม
    # energy_window: ขนาดด้านหน้าต่างเฉลี่ยพลังงาน หน่วยเป็นพิกเซลในแบนด์
    #   ไม่ใช่พิกเซลภาพต้นฉบับ เช่น Haar ระดับ 2 มีระยะห่างตัวอย่างราว 4 พิกเซลภาพ
    #   พื้นที่รองรับจริงยังขึ้นกับความยาวฟิลเตอร์ด้วย
    # dominance_ratio: พลังงานอันดับหนึ่งต้องมากกว่าอันดับสองตามอัตราส่วนนี้
    # eps: สเกลขั้นต่ำที่ใช้กันค่าศูนย์ ไม่ใช่ threshold ตัดสินว่ามีรอยเสีย
    # * บังคับให้พารามิเตอร์หลังจากนั้นส่งด้วยชื่อ เช่น variant="robust"
    # grain_consistency: สัดส่วนภาพ Train ที่ต้องโหวตแบนด์เด่นตรงกัน
    # grain_weight: น้ำหนักขั้นต่ำในการสร้างน้ำหนักฐานของลายไม้สำหรับ robust
    # grain_z: จำนวนหน่วย robust scale ก่อนเริ่มผ่อนการกดแบนด์ลายไม้
    # robust_floor: ค่าต่ำสุดของสเกลการกระจายในโดเมน log-energy
    # padding: ขอบสะท้อนที่เพิ่มก่อน DWT ต้องหารด้วย 2**level ลงตัว
    # scale_weights: น้ำหนักต่อระดับ เรียงจากหยาบไปละเอียด มีจำนวนเท่ากับ level
    def __init__(self, category="wood", wavelet="haar", level=2,
                 energy_window=5, dominance_ratio=2.0, eps=1e-6, *,
                 variant="baseline", grain_consistency=0.75, grain_weight=0.05,
                 grain_z=3.0, robust_floor=0.1, padding=0, scale_weights=None):
        # สูตรนี้รองรับเฉพาะ wood และ leather จึงปฏิเสธหมวดอื่นทันที
        if category not in ("wood", "leather"):
            raise ValueError("category must be 'wood' or 'leather'")
        # เปลี่ยนชื่อฐานเป็นออบเจ็กต์เพื่ออ่าน dec_len หรือความยาวฟิลเตอร์ได้
        self.category, self.wavelet = category, pywt.Wavelet(wavelet)
        # bool เป็นชนิดย่อยของ int ใน Python จึงต้องกัน True/False แยกต่างหาก
        # dwt_max_level จำกัดความลึกตามขนาดภาพและความยาวฟิลเตอร์
        # ฟิลเตอร์ยาวมีผลจากขอบมากกว่า จึงไม่ได้ใช้ level สูงได้เท่ากันทุกฐาน
        if isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)):
            raise ValueError("level must be a positive integer")
        if not 1 <= level <= pywt.dwt_max_level(256, self.wavelet.dec_len):
            raise ValueError("level is outside the supported range for 256x256 images")
        # หน้าต่างต้องเป็นจำนวนเต็มบวกคี่ เช่น 3, 5, 9 เพื่อมีตำแหน่งกลางชัดเจน
        if isinstance(energy_window, (bool, np.bool_)) or not isinstance(energy_window, (int, np.integer)):
            raise ValueError("energy_window must be a positive odd integer")
        if energy_window < 1 or energy_window % 2 == 0:
            raise ValueError("energy_window must be a positive odd integer")
        # ปฏิเสธ NaN/inf; dominance_ratio ต้อง >1 และ eps ต้อง >0
        if not np.isfinite([dominance_ratio, eps]).all() or dominance_ratio <= 1 or eps <= 0:
            raise ValueError("dominance_ratio must exceed 1 and eps must be positive, both finite")
        self.level, self.energy_window = int(level), int(energy_window)
        self.dominance_ratio, self.eps = dominance_ratio, eps
        # baseline ใช้ mean/std และกดแบนด์ลายไม้ทั้งแบนด์
        # robust ใช้ median/MAD ของ log-energy และกดลายไม้ตามพลังงานแต่ละตำแหน่ง
        if variant not in ("baseline", "robust"):
            raise ValueError("variant must be 'baseline' or 'robust'")
        # ตรวจช่วงค่าของพารามิเตอร์ robust แม้ขณะเลือกใช้ baseline
        # grain_z=0 ใช้ได้ แต่ robust_floor ต้องมากกว่า 0 เพื่อให้หารได้
        if (not np.isfinite([grain_consistency, grain_weight, grain_z, robust_floor]).all()
                or not 0 < grain_consistency <= 1 or not 0 <= grain_weight <= 1
                or grain_z < 0 or robust_floor <= 0):
            raise ValueError("invalid grain consistency, weight, deviation or robust floor")
        # padding อยู่ในช่วง 0..256 และสอดคล้องกับการลดขนาด 2**level
        # เช่น level=4 ใช้ padding=16, 32 ได้ แต่ใช้ 3 ไม่ได้
        if (isinstance(padding, (bool, np.bool_)) or not isinstance(padding, (int, np.integer))
                or not 0 <= padding <= 256 or padding % (2 ** level)):
            raise ValueError("padding must be a multiple of 2**level between 0 and 256")
        # ไม่กำหนด -> ทุกระดับมีน้ำหนัก 1
        # น้ำหนัก 0 ปิดการมีส่วนร่วมของระดับนั้นได้ แต่ห้ามเป็น 0 ทุกระดับพร้อมกัน
        weights = np.ones(level) if scale_weights is None else np.asarray(scale_weights, dtype=float)
        if (weights.shape != (level,) or not np.isfinite(weights).all()
                or (weights < 0).any() or weights.sum() <= 0):
            raise ValueError("scale_weights must contain level non-negative finite weights with positive sum")
        # copy แยกอาร์เรย์จากภายนอก การแก้ weights ภายหลังจึงไม่เปลี่ยนโมเดลนี้
        self.variant, self.padding, self.scale_weights = variant, int(padding), weights.copy()
        self.grain_consistency, self.grain_weight = grain_consistency, grain_weight
        self.grain_z, self.robust_floor = grain_z, robust_floor
        # ชื่อลงท้าย _ เป็นสถานะจาก fit ตามธรรมเนียมในงาน ML
        # mean/std/center/scale/band_weights มีรูป (level, 3): แถว=ระดับ คอลัมน์=H,V,D
        # grain_bands_ เป็น tuple ต่อระดับ เช่น ("v", "v") หรือ (None, None)
        # None เริ่มต้นบอกว่ายังไม่มีสถิติให้ score ใช้งาน
        self.energy_mean_ = self.energy_std_ = self.grain_bands_ = None
        self.energy_center_ = self.energy_scale_ = self.band_weights_ = None

    # helper ภายใน (ชื่อขึ้นต้น _) เตรียมภาพและแยก DWT ใช้ร่วมกันใน fit/score
    def _decompose(self, img):
        # รับเฉพาะ NumPy array ขนาด 256 x 256 แบบเทา หรือ RGB 3 ช่อง
        # ไม่ resize ให้ และไม่รับ RGBA หรืออาร์เรย์ (256,256,1)
        if not isinstance(img, np.ndarray) or img.shape not in ((256, 256), (256, 256, 3)):
            raise ValueError("image must be a 256x256 RGB or grayscale NumPy array")
        # รับ uint8 หรือ floating point; ไม่รับ integer ชนิดอื่นหรือ complex
        if img.dtype != np.uint8 and img.dtype.kind != "f":
            raise ValueError("image must be uint8 or floating point")
        # หากอ่านด้วย cv2.imread ซึ่งให้ BGR ต้องแปลงเป็น RGB ก่อนส่งเข้ามา
        # ตรวจ finite หลังแปลง เพราะข้อมูลที่ใช้จริงต้องไม่มี NaN/inf
        gray = to_gray_float(img)
        if not np.isfinite(gray).all():
            raise ValueError("image must contain only finite values")
        # เพิ่มขอบแบบ reflect ก่อนแยก DWT เพื่อลดผลขอบในบริเวณที่สนใจ
        # เป็นคนละขั้นกับ symmetric ของ DWT; ภายหลังจะตัดขอบที่เพิ่มเองใน _crop
        if self.padding:
            gray = np.pad(gray, self.padding, mode="reflect")
        # Preserve baseline arithmetic for ordinary inputs; avoid DWT overflow
        # for finite but unusually large float32 inputs.
        # กรณี float32 มีค่าสูงมาก ให้ใช้ float64 เพื่อกันการรวมค่าระหว่าง DWT ล้น
        # ภาพทั่วไปยังคงคำนวณแบบเดิม การแปลงนี้ไม่ได้ปรับความเข้มภาพ
        if np.max(np.abs(gray)) > np.finfo(np.float32).max / (4 * 2 ** self.level):
            gray = gray.astype(np.float64)
        # คืน [A_L, (H_L,V_L,D_L), ..., (H_1,V_1,D_1)] เรียงหยาบไปละเอียด
        # symmetric ขยายขอบแบบสะท้อนรวมตัวอย่างขอบ เพื่อใช้ฟิลเตอร์ใกล้ขอบภาพ
        return pywt.wavedec2(gray, self.wavelet, mode="symmetric", level=self.level)

    # E(x,y) = ค่าเฉลี่ย detail(u,v)**2 ภายในหน้าต่างรอบ (x,y)
    # ยกกำลังสองเพื่อไม่ให้สัมประสิทธิ์บวก/ลบหักล้างกัน และเน้นรายละเอียดที่แรง
    # blur เป็น box mean บนแบนด์ที่ลดขนาดแล้ว ไม่ใช่ Gaussian บนภาพต้นฉบับ
    # แปลง float64 ก่อนยกกำลังสองเพื่อรองรับช่วงค่าที่กว้างขึ้น
    def _energy(self, detail):
        return cv2.blur(detail.astype(np.float64) ** 2, (self.energy_window, self.energy_window))

    # เลือกส่วน [p:p+256,p:p+256] ให้ตรงพิกัดภาพเดิม แล้วแปลงผลเป็น float32
    # minimum จำกัดเฉพาะค่าที่เกินช่วง float32 ไม่ได้ normalize แต่ละภาพเป็น 0..1
    # คะแนนจึงยังใช้สเกลร่วมกันเมื่อใช้โมเดลและพารามิเตอร์เดียวกัน
    def _crop(self, result):
        p = self.padding
        # Saturate only at the representable float32 limit, never per image.
        return np.minimum(result[p:p + 256, p:p + 256], np.finfo(np.float32).max).astype(np.float32)

    # เรียนรู้จากภาพปกติ ไม่ใช้ mask หรือการฝึก neural network
    # รับ iterable เช่น list หรือ generator จึงป้อนภาพทีละภาพได้
    # baseline สะสมสถิติ ส่วน robust เก็บตัวอย่าง log-energy เพิ่มในหน่วยความจำ
    def fit(self, good_imgs):
        """Stream normal local energy statistics; caller supplies good Train only."""
        self.energy_mean_ = self.energy_std_ = self.grain_bands_ = None
        self.energy_center_ = self.energy_scale_ = self.band_weights_ = None
        # บรรทัดก่อนหน้านี้ล้างสถิติเดิม: fit ซ้ำคือเรียนใหม่ ไม่ได้เรียนสะสมต่อ
        # ถ้ารอบใหม่ล้มเหลว score จะใช้สถิติเก่าต่อไม่ได้
        self.training_count_ = 0
        # total สะสม mean(E) ของแต่ละภาพ; second สะสม mean(E**2)
        # E คือแผนที่ค่าเฉลี่ย detail**2 แล้ว จึงอย่าสับสน E**2 กับ detail**2
        # votes นับว่ากี่ภาพที่แต่ละแบนด์มีพลังงานเฉลี่ยสูงสุดในระดับนั้น
        total = np.zeros((self.level, 3), dtype=np.float64)
        second = np.zeros_like(total)
        votes = np.zeros_like(total)
        count = 0
        # robust ใช้ samples สำหรับสถิติ log-energy และ image_means สำหรับ
        # median ข้ามภาพของพลังงานเฉลี่ยแต่ละแบนด์ เพื่อเลือกทิศลายพื้นผิว
        samples, image_means = [], []
        # อ่าน Train รอบเดียว; count เพิ่มเมื่อประมวลผลภาพหนึ่งภาพครบแล้ว
        for img in good_imgs:
            means = np.empty_like(total)
            sampled = []
            # [1:] ข้าม A ใช้เฉพาะรายละเอียด; แต่ละ details มี H,V,D ตามลำดับ
            # scale=0 คือระดับหยาบที่สุด และ scale สุดท้ายคือระดับละเอียดที่สุด
            for scale, details in enumerate(self._decompose(img)[1:]):
                for band, detail in enumerate(details):
                    energy = self._energy(detail)
                    # ย่อทั้ง energy map เป็นค่าเดียวเพื่อใช้เลือกแบนด์เด่น
                    # second จะใช้หาความแปรปรวนของ E รวมทุกตำแหน่ง/ภาพภายหลัง
                    means[scale, band] = energy.mean()
                    second[scale, band] += np.mean(energy ** 2)
                    if self.variant == "robust":
                        # Exclude filter/energy support touching the extension.
                        # ตัดตัวอย่างใกล้ขอบตามกฎ margin ที่โค้ดกำหนด
                        # หน่วยเป็นพิกเซลแบนด์ ไม่ใช่พิกเซลภาพต้นฉบับ
                        # ถ้า level สูง/หน้าต่างใหญ่จนด้านในว่าง จะปฏิเสธแทนใช้สถิติที่ไม่มีข้อมูล
                        margin = self.wavelet.dec_len + self.energy_window // 2
                        interior = energy[margin:-margin, margin:-margin]
                        if not interior.size:
                            raise ValueError("level/window leaves no interior energy samples")
                        # Bounded, deterministic stratified samples: <=1024/band/image.
                        # เลือกไม่เกิน 1024 ตำแหน่งกระจายตามดัชนีหลัง flatten โดยไม่สุ่ม
                        # อินพุตเดิมจึงให้ตัวอย่างเดิม แต่หน่วยความจำรวมยังโตตามจำนวนภาพ Train
                        ids = np.linspace(0, interior.size - 1, min(interior.size, 1024), dtype=int)
                        # log1p(t)=log(1+t) บีบช่วงพลังงานที่กระจายกว้าง
                        # นี่เป็นการแปลงโดเมน ไม่ใช่ normalize คะแนนแต่ละภาพ
                        sampled.append(np.log1p(interior.ravel()[ids] / self.eps))
                # โหวตหนึ่งแบนด์ต่อภาพต่อระดับ; argmax เลือกตัวแรกหากค่าเสมอกัน
                # ยังต้องผ่านเงื่อนไขอัตราส่วนด้วย จึงไม่ใช่ว่าถูกโหวตแล้วจะถูกกดเสมอ
                votes[scale, np.argmax(means[scale])] += 1
            # สะสมเมื่อภาพนี้ประมวลผลครบทุกระดับ/แบนด์แล้ว
            total += means
            if self.variant == "robust":
                samples.append(sampled)
                image_means.append(means)
            count += 1
        # Train ว่างทำให้ไม่มีสถิติพื้นผิวปกติ จึงต้องแจ้งข้อผิดพลาด
        if not count:
            raise ValueError("good_imgs must contain at least one good training image")

        # ภาพแต่ละใบมีขนาดแบนด์ตรงกัน การเฉลี่ย mean รายภาพจึงเป็น mean รวม
        # robust เลือกทิศด้วย median ของ mean รายภาพ เพื่อลดอิทธิพลภาพพลังงานสูง
        # ทั้งสอง variant เก็บ mean/std แต่ robust ใช้ center/scale ในสูตรคะแนน
        mean = total / count
        selection = np.median(image_means, axis=0) if self.variant == "robust" else mean
        grain = []
        # เริ่มน้ำหนักทุกแบนด์ที่ 1 แล้วลดเฉพาะแบนด์ลายเด่นของ wood
        weights = np.ones_like(mean)
        for scale, energies in enumerate(selection):
            # argsort คืนดัชนีเรียงพลังงานน้อย -> มาก
            # order[-1] คืออันดับหนึ่ง; order[-2] คืออันดับสอง
            order = np.argsort(energies)
            strongest = order[-1]
            # เงื่อนไขแรก: อันดับหนึ่ง > ratio * max(อันดับสอง,eps) อย่างเคร่งครัด
            # เช่น ratio=2 ต้องมากกว่าสองเท่า ไม่รวมเท่ากัน
            # เงื่อนไขถัดมา: สัดส่วนภาพที่โหวตแบนด์นี้ต้อง >= grain_consistency
            # เช่น 4 ภาพและ consistency=.75 ต้องโหวตตรงกันอย่างน้อย 3 ภาพ
            directional = energies[strongest] > self.dominance_ratio * max(energies[order[-2]], self.eps)
            consistent = votes[scale, strongest] / count >= self.grain_consistency
            # ผ่านทั้งสองเงื่อนไขจึงระบุชื่อแบนด์ลายเด่น ไม่ผ่านใช้ None
            # None หมายถึงไม่เลือกแบนด์ให้กด ไม่ได้ยืนยันว่าไม่มีลายพื้นผิว
            grain.append(("h", "v", "d")[strongest] if directional and consistent else None)
            if directional and consistent and self.category == "wood":
                # Weakly directional textures retain more grain than strong ones.
                # base = grain_weight + (1-grain_weight)*(อันดับสอง/อันดับหนึ่ง)
                # ยิ่งทิศเด่นชัด อัตราส่วนยิ่งเล็ก น้ำหนักยิ่งเข้าใกล้ grain_weight
                # ทิศเด่นน้อยลงจะเก็บรายละเอียดลายไว้มากขึ้น
                # baseline เก็บตารางนี้ด้วย แต่ไม่ได้ใช้ในสูตรคะแนน
                ratio = energies[order[-2]] / max(energies[strongest], self.eps)
                weights[scale, strongest] = self.grain_weight + (1 - self.grain_weight) * ratio
        if self.variant == "robust":
            # robust calibrate แยกทุกแบนด์/ระดับ โดยใช้ log-energy
            # sampled เพิ่มตาม scale แล้ว band จึงแทนด้วย feature ลำดับ 0..3*level-1 ได้
            centers, spreads = [], []
            for feature in range(3 * self.level):
                # รวมตัวอย่าง feature เดียวกันจากทุกภาพ
                # center = median(values); MAD = median(abs(values-center))
                # scale = max(1.4826*MAD, robust_floor)
                # median/MAD ลดอิทธิพลค่าผิดกลุ่มเมื่อเทียบกับ mean/std
                # 1.4826 เป็นตัวปรับสเกลเมื่อเทียบกับ Gaussian ไม่ใช่หลักฐานว่าข้อมูลเป็น Gaussian
                # ค่าคะแนนจากสูตรนี้ยังไม่ใช่ความน่าจะเป็น
                values = np.concatenate([sample[feature] for sample in samples])
                center = np.median(values)
                centers.append(center)
                spreads.append(max(1.4826 * np.median(np.abs(values - center)), self.robust_floor))
            # คืนรูป feature เป็นตาราง (level,3) เพื่อเลือกด้วย [scale,band]
            self.energy_center_ = np.array(centers).reshape(self.level, 3)
            self.energy_scale_ = np.array(spreads).reshape(self.level, 3)
        self.band_weights_ = weights
        self.energy_mean_ = mean
        # std(E) = sqrt(E[E**2] - E[E]**2) รวมทั้งตำแหน่งในแบนด์และภาพ
        # ไม่ใช่ std ของค่าเฉลี่ยรายภาพ และไม่ใช่การเรียนสถิติแยกทุกพิกัด
        # maximum(...,0) กันค่าติดลบเล็กน้อยจาก floating point ก่อนถอดราก
        self.energy_std_ = np.sqrt(np.maximum(second / count - mean ** 2, 0))
        # Leather retains every detail band, even if training happens to be directional.
        # leather เก็บรายละเอียดครบทุกทิศ แม้ Train จะมีทิศเด่นก็ตาม
        self.grain_bands_ = tuple(grain) if self.category == "wood" else (None,) * self.level
        self.training_count_ = count
        # คืนออบเจ็กต์เดิมเพื่อเขียน model = Method(...).fit(images) ได้
        return self

    # ใช้สถิติที่เรียนรู้ตรวจภาพหนึ่งภาพ โดยไม่มีการเรียนรู้เพิ่มจากภาพนี้
    # คืนคะแนนต่อพิกเซล ไม่จำเป็นต้องมีค่าสูงสุดเท่ากับ 1
    def score(self, img) -> np.ndarray:
        """Return raw reconstruction magnitude (Wood) or energy deviation (Leather)."""
        # ป้องกันทั้งกรณีไม่เคย fit และ fit รอบล่าสุดล้มเหลว
        if self.energy_mean_ is None:
            raise RuntimeError("fit(good_imgs) must succeed before score(img)")
        coeffs = self._decompose(img)
        # LEATHER: ตรวจว่าพื้นผิวหยาบหรือเรียบต่างจากปกติเท่าไร
        # ใช้ทุกแบนด์รายละเอียด และไม่ทำ inverse DWT แบบเส้นทาง wood
        if self.category == "leather":
            # สะสมบนขนาดภาพรวมขอบที่เพิ่มไว้ แล้วค่อย crop กลับเป็น 256 x 256
            size = 256 + 2 * self.padding
            result = np.zeros((size, size), dtype=np.float64)
            for scale, details in enumerate(coeffs[1:]):
                for band, detail in enumerate(details):
                    energy = self._energy(detail)
                    if self.variant == "robust":
                        # robust: abs(log(1+E/eps)-center) / scale
                        # abs ทำให้พลังงานสูงหรือต่ำผิดปกติล้วนให้คะแนนสูงได้
                        deviation = np.abs(np.log1p(energy / self.eps) - self.energy_center_[scale, band])
                        deviation /= self.energy_scale_[scale, band]
                    else:
                        # baseline: abs(E-mean_E) / max(std_E,eps)
                        # หาก Train เรียบสนิท std อาจเป็นศูนย์ จึงต้องใช้ eps กันการหารศูนย์
                        # ค่าที่ได้เป็นขนาดความต่างในหน่วยการกระจาย ไม่ใช่ความเชื่อมั่น
                        spread = max(self.energy_std_[scale, band], self.eps)
                        deviation = np.abs(energy - self.energy_mean_[scale, band]) / spread
                    # แต่ละแบนด์มีขนาดต่างกัน ต้องขยายสู่ขนาดเดียวกันก่อนรวม
                    # INTER_LINEAR ผสมค่าจุดข้างเคียง ไม่ใช่ inverse DWT
                    # น้ำหนักระดับเป็น 0 จะไม่เพิ่มคะแนน แต่ยังคำนวณ deviation อยู่
                    result += self.scale_weights[scale] * cv2.resize(deviation, (size, size), interpolation=cv2.INTER_LINEAR)
            # เฉลี่ยแบบถ่วงน้ำหนัก โดยมี 3 แบนด์ต่อระดับ จึงหาร 3*sum(weights)
            # level=2 และ weights=(1,1) เท่ากับหารด้วย 6
            return self._crop(result / (3 * self.scale_weights.sum()))

        # WOOD: สร้างภาพกลับจากรายละเอียดที่เหลือหลังการกดลายพื้นหลัง
        # ตั้ง A_L เป็นศูนย์เพื่อตัดภาพหยาบและความเข้มพื้นหลังออก
        # residual เป็นรายการสัมประสิทธิ์ที่เลือก ไม่ใช่ภาพลบ mean พิกเซล
        residual = [np.zeros_like(coeffs[0])]
        # จับคู่แบนด์ลายเด่นที่เรียนรู้กับรายละเอียดภาพที่จะตรวจ
        # grain=None จะไม่ตรงกับชื่อใด จึงเก็บทุกแบนด์ในระดับนี้
        for scale, (grain, details) in enumerate(zip(self.grain_bands_, coeffs[1:])):
            kept = []
            for band, (name, detail) in enumerate(zip(("h", "v", "d"), details)):
                # แบนด์ที่ไม่ใช่ลายเด่นใช้น้ำหนัก 1 ก่อนถ่วงน้ำหนักระดับ
                weight = 1.0
                if name == grain:
                    # baseline กดแบนด์ลายเด่นทิ้งทั้งหมด
                    # robust จะคำนวณน้ำหนักรายตำแหน่งตามความต่างของพลังงาน
                    weight = 0.0
                    if self.variant == "robust":
                        # signed deviation ในโดเมน log-energy ไม่ใช้ abs
                        # จึงผ่อนการกดเฉพาะบริเวณที่พลังงานสูงกว่าปกติมากพอ
                        z = (np.log1p(self._energy(detail) / self.eps) - self.energy_center_[scale, band])
                        # excess = max((log_E-center)/scale-grain_z,0)
                        # ไม่เกิน grain_z -> excess=0 -> ใช้น้ำหนักฐานเท่านั้น
                        excess = np.maximum(z / self.energy_scale_[scale, band] - self.grain_z, 0)
                        base = self.band_weights_[scale, band]
                        # excess/(1+excess) โตต่อเนื่องจาก 0 เข้าใกล้ 1
                        # weight จึงเริ่มที่ base แล้วเข้าใกล้ 1 เมื่อผิดปกติมาก
                        # weight เป็นอาร์เรย์ขนาดเท่าแบนด์ ไม่ใช่ค่าเดียวทั้งภาพ
                        weight = base + (1 - base) * excess / (1 + excess)
                if self.variant == "baseline":
                    # baseline ตั้งแบนด์ลายเป็นศูนย์ แบนด์อื่นใช้สัมประสิทธิ์เดิม
                    kept_detail = np.zeros_like(detail) if name == grain else detail
                else:
                    # robust คูณสัมประสิทธิ์ด้วยน้ำหนัก โดยยังรักษาเครื่องหมายไว้
                    kept_detail = detail * weight
                # wood ถ่วงน้ำหนักที่สัมประสิทธิ์ก่อนสร้างภาพกลับ
                # ไม่มีหาร sum(weights) แบบ leather จึงเปลี่ยนขนาดคะแนนโดยตรง
                if self.scale_weights[scale] != 1:
                    kept_detail = kept_detail * self.scale_weights[scale]
                kept.append(kept_detail)
            # ประกอบรายการให้มีโครงสร้างเดียวกับผลจาก wavedec2
            residual.append(tuple(kept))
        # inverse DWT ใช้ฐานและโหมดขอบเดียวกับตอนแยก
        # สร้างภาพจากสัมประสิทธิ์ที่มีเครื่องหมาย แล้วจึง abs ให้คะแนนไม่ติดลบ
        # คะแนนคือความแรงของรายละเอียดที่เหลือ ไม่ได้หัก normal map ซ้ำอีกครั้ง
        rec = pywt.waverec2(residual, self.wavelet, mode="symmetric")
        return self._crop(np.abs(rec))


# ชื่อคลาสที่ run.py ใช้ในขั้น specific ของ wood/leather
# สืบทอด fit/score จาก Method และเปลี่ยนเพียงความลึกเริ่มต้นตามหมวด
class Wavelet(Method):
    """Named method for the team runner; category selects Wood or Leather.

    The runner must pass category='leather' for Leather. Explicit parameters
    override the Val-selected depth; Method() retains the original baseline.
    """

    def __init__(self, category="wood", **params):
        # setdefault ใส่ค่าเฉพาะเมื่อผู้เรียกไม่ได้ระบุ level
        # Wavelet(category="wood",level=2) จึงยังใช้ level=2 ตามที่ส่งมา
        # ค่า wood=4 เป็นค่าที่ต้นฉบับเลือกจาก Val diagnostics
        # ไม่ใช่การหาความลึกที่ดีที่สุดอัตโนมัติใน fit
        params.setdefault("level", 4 if category == "wood" else 2)
        super().__init__(category=category, **params)


# factory เป็นทางลัดสร้าง Wavelet ตามหมวด แล้วส่งพารามิเตอร์ต่อทั้งหมด
# for_category("wood") เท่ากับ Wavelet(category="wood")
# ความลึก wood เดิมใช้ for_category("wood",level=2) หรือ Method()
def for_category(category, **params):
    """Val-selected Wood depth; Leather baseline. Explicit parameters take priority.

    Original Wood: for_category('wood', level=2), or Method().
    Robust variants remain experimental; the selected rule is hard suppression.
    """
    if category in ("wood", "leather"):
        return Wavelet(category=category, **params)
    raise ValueError(f"Wavelet is not used for {category!r}; it covers wood, leather")
