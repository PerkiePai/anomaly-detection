# คู่มืออ่านโค้ด Tile ภาษาไทย — สำเนาจาก src/methods/tile.py
# เพิ่มเฉพาะคอมเมนต์ คำสั่ง สูตร และ docstring เหมือนต้นฉบับ
# ใช้อ่านประกอบหรือ import จากรากโปรเจกต์ โดยไม่ต้องเปลี่ยน run.py
# สำเนานี้ไม่อัปเดตตามต้นฉบับโดยอัตโนมัติเมื่อมีการแก้ไขในอนาคต
#
# แนวคิดของวิธีนี้
#   พื้นผิวกระเบื้องปกติมีความสว่างและความแปรปรวนเฉพาะบริเวณอยู่ในช่วงหนึ่ง
#   รอยด่างอาจทำให้ค่าเฉลี่ยความสว่างเปลี่ยน ส่วนรอยแตก/พื้นผิวเปลี่ยน
#   อาจทำให้ส่วนเบี่ยงเบนมาตรฐานภายในหน้าต่างเปลี่ยน
#   จึงใช้คุณลักษณะ 2 อย่างต่อขนาดหน้าต่าง: local mean และ local std
#   วิธีนี้ใช้สถิติภาพโดยตรง ไม่ได้ใช้ wavelet หรือ neural network
#
# ลำดับการทำงาน
#   good Train -> แปลงภาพเทา -> ลดแสงไม่สม่ำเสมอถ้าเปิด flatten
#              -> คำนวณคุณลักษณะเฉพาะบริเวณ -> fit เก็บสถิติพื้นผิวปกติ
#   ภาพที่จะตรวจ -> เตรียมภาพและคำนวณคุณลักษณะแบบเดียวกัน
#                -> เปรียบเทียบกับสถิติ Train -> คะแนนต่อพิกเซล
#   ผลคือ ndarray float32 ขนาด 256 x 256 ไม่ใช่ mask ที่แบ่งดี/เสียเป็น 0/1
#   ค่าสูงหมายถึงคุณลักษณะต่างจากพื้นผิวปกติมาก ไม่ใช่ความน่าจะเป็น
#   ยังไม่มีการทำ smoothing หลังคำนวณคะแนน, threshold หรือ morphology ในคลาสนี้
#
# คำว่า std มี 2 ความหมายที่ต้องแยกให้ออก
#   1) local std: ความกระจายของความเข้มในหน้าต่างรอบพิกเซล เป็นคุณลักษณะพื้นผิว
#   2) feature_std_: ความกระจายของค่าคุณลักษณะจากตำแหน่ง/ภาพ Train ทั้งหมด
#      ใช้เป็นหน่วยวัดความต่างตอน score ไม่ใช่ local std ของภาพที่จะตรวจ
#   สถิติ Train เป็นค่ารวมต่อคุณลักษณะ ไม่ได้เก็บค่าเฉลี่ยแยกทุกพิกัดภาพ
#   จึงต่างจากการใช้ภาพต้นแบบที่เปรียบเทียบพิกเซลตำแหน่งเดิมโดยตรง
#
# ตัวอย่างการใช้ในโค้ดที่รันจากรากโปรเจกต์
#   from src.methods.tile_commented import Tile, Method, for_category
#   model = Tile()                         # หน้าต่างเริ่มต้น 15 x 15
#   model.fit(good_train_images)            # iterable ของภาพปกติเท่านั้น
#   anomaly_map = model.score(test_image)   # float32 ขนาด 256 x 256
#   original_model = Method()              # หน้าต่างเดิม 9 x 9
#   robust_model = Tile(variant="robust", local_windows=(3, 9))
#   prepared_model = Tile(flatten=False)   # เมื่อภาพถูก flatten จากภายนอกแล้ว
#
# ข้อควรจำ
#   fit และ score ต้องใช้ preprocessing และสเกลความเข้มที่สอดคล้องกัน
#   หาก preprocess ภายนอกด้วย flatten_illumination แล้ว ให้ตั้ง flatten=False
#   fit ไม่ตรวจ label ผู้เรียกต้องส่งเฉพาะ good Train เพื่อไม่ให้ข้อมูลรั่ว
#   robust/multi-window เป็นทางเลือกทดลอง ไม่ได้ยืนยันว่าดีกว่า baseline เสมอ
#   ข้อความสถานะการทดลองใน docstring ด้านล่างคัดลอกจากต้นฉบับ
#   ไม่ใช่ผลประเมินใหม่จากการเพิ่มคอมเมนต์ในไฟล์นี้

"""Tile: local intensity/texture deviations from good Train statistics (Tier 2).

Input: 256x256 RGB or gray, uint8 or shared preprocessed float. Output: raw
continuous 256x256 float32 scores; no smoothing, thresholding or morphology.
Set flatten=False when the runner already flattens illumination. Fit and score
must use the same preprocessing. variant='baseline' preserves the original;
'robust' uses sampled Train medians/MADs, optionally over several windows.
Tile() selects 15x15 from fixed-split Val diagnostics; Method() keeps the
original 9x9 baseline. for_category() remains a compatible factory.
Shared-evaluator confirmation/Test are pending.

Karimi & Asemani (2014), doi:10.1016/j.isatra.2013.11.015, reviews statistical
tile inspection and its defect-size limitations. The multi-window combination
here is our adaptation, not their algorithm. Median/MAD follows Rousseeuw &
Croux (1993), doi:10.1080/01621459.1993.10476408. The shared additive Gaussian
flattening is retained; it is not the logarithmic Retinex of Jobson et al.
(1997), doi:10.1109/83.557356. Thresholds/morphology remain downstream.
"""
# OpenCV ใช้ box blur สำหรับ local moments; NumPy ใช้อาร์เรย์และสถิติ
import cv2
import numpy as np

# to_gray_float: RGB -> เทา และ uint8 -> float32/255
# ถ้าเป็น float อยู่แล้วจะไม่หาร 255 ซ้ำ และไม่บังคับให้อยู่ใน [0,1]
# flatten_illumination: I - GaussianBlur(I,sigma) + mean(I)
# เป็นการลบแสงที่เปลี่ยนช้าแล้วเติมความสว่างเฉลี่ยกลับ ไม่ใช่ logarithmic Retinex
from src.preprocess import flatten_illumination, to_gray_float


# คลาสหลักใช้ได้ทั้ง baseline และ robust และรองรับหลายขนาดหน้าต่าง
class Method:
    """Learn local mean/std statistics; score both brighter and darker deviations.

    sigma: shared illumination-flattening Gaussian scale, in pixels.
    flatten: apply illumination flattening inside this method (default True).
    local_window: odd window for local intensity mean and texture std.
    eps: minimum Train feature std for stable normalization.
    variant: 'baseline' mean/std calibration or experimental 'robust' median/MAD.
    local_windows: optional odd windows, e.g. (3, 9) for cracks and texture.
        None preserves the single local_window. Scores average all features.
    """

    # sigma: สเกล Gaussian ที่ใช้ประมาณแสงพื้นหลัง หน่วยเป็นพิกเซล
    #   ไม่ใช่ความกว้างของหน้าต่างที่ใช้คำนวณ local mean/std
    # flatten: เปิดการลดแสงไม่สม่ำเสมอภายในเมธอด ค่าเริ่มต้น True
    # local_window: ความกว้างหน้าต่างสี่เหลี่ยม เมื่อไม่ได้กำหนด local_windows
    # eps: สเกลขั้นต่ำในการหารเพื่อกันค่าศูนย์ ไม่ใช่ threshold ของรอยเสีย
    # * บังคับให้พารามิเตอร์ด้านหลังส่งด้วยชื่อ เช่น variant="robust"
    # variant: baseline ใช้ mean/std; robust ใช้ median/MAD ของคุณลักษณะ
    # local_windows: หลายขนาด เช่น (3,9) จะได้ 4 คุณลักษณะต่อพิกเซล
    # หน้าต่างเล็กเน้นโครงสร้างเล็กกว่า หน้าต่างใหญ่รวมบริบทกว้างกว่า
    # การเฉลี่ยในหน้าต่างอาจทำให้รอยเล็กจางหรือแผนที่รอยขยายรอบตำแหน่งจริง
    def __init__(self, sigma=25, flatten=True, local_window=9, eps=1e-3, *,
                 variant="baseline", local_windows=None):
        # ปฏิเสธ NaN/inf และค่าที่ไม่เป็นบวกก่อนนำไป blur หรือใช้เป็นตัวหาร
        if not np.isfinite([sigma, eps]).all() or sigma <= 0 or eps <= 0:
            raise ValueError("sigma and eps must be positive and finite")
        # ต้องเป็น bool จริง เช่น True/False ไม่ใช้เลข 1/0 แทน
        if not isinstance(flatten, bool):
            raise ValueError("flatten must be a boolean")
        # bool เป็นชนิดย่อยของ int ใน Python จึงต้องปฏิเสธแยกต่างหาก
        # หน้าต่างเป็นจำนวนเต็มบวกคี่ เช่น 1,3,9,15 เพื่อมีจุดกึ่งกลางชัดเจน
        # width=1 ใช้ได้ แต่ local std จะเป็นศูนย์เพราะหน้าต่างมีพิกเซลเดียว
        if isinstance(local_window, (bool, np.bool_)) or not isinstance(local_window, (int, np.integer)):
            raise ValueError("local_window must be a positive odd integer")
        if local_window < 1 or local_window % 2 == 0:
            raise ValueError("local_window must be a positive odd integer")
        self.sigma, self.flatten = sigma, flatten
        self.local_window, self.eps = int(local_window), eps
        # ตรวจชื่อให้ถูกต้อง แทนการเลือกสูตรอื่นเงียบ ๆ เมื่อสะกดผิด
        if variant not in ("baseline", "robust"):
            raise ValueError("variant must be 'baseline' or 'robust'")
        # local_windows มีลำดับความสำคัญเหนือ local_window เมื่อระบุมา
        # หากไม่ระบุ แปลง local_window เป็น tuple สมาชิกเดียว เพื่อใช้ลูปเดียวกัน
        # local_window ยังถูกตรวจความถูกต้องข้างต้น แม้จะเลือกใช้ local_windows
        windows = (local_window,) if local_windows is None else tuple(local_windows)
        # ห้ามรายการว่าง และทุกขนาดต้องเป็นจำนวนเต็มบวกคี่
        # ไม่ได้จำกัดขนาดสูงสุดตรงนี้ แต่ robust ต้องเหลือพื้นที่ด้านในให้สุ่มตัวอย่าง
        if not windows or any(isinstance(w, (bool, np.bool_)) or not isinstance(w, (int, np.integer))
                              or w < 1 or w % 2 == 0 for w in windows):
            raise ValueError("local_windows must contain positive odd integers")
        # ไม่ให้หน้าต่างซ้ำ เพราะจะนับคุณลักษณะเดิมซ้ำในการเฉลี่ยคะแนน
        if len(set(windows)) != len(windows):
            raise ValueError("local_windows must not contain duplicates")
        self.variant, self.local_windows = variant, windows
        # ชื่อลงท้าย _ เป็นสถิติที่เรียนรู้จาก fit ตามธรรมเนียมงาน ML
        # แต่ละอาร์เรย์มีรูป (F,) โดย F = 2 * จำนวนหน้าต่าง
        # เช่น windows=(3,9) ลำดับคือ [mean3,std3,mean9,std9]
        # center/scale ใช้ใน robust; mean/std ใช้ใน baseline
        # ค่า None เริ่มต้นบอกว่ายังไม่มีสถิติพร้อมสำหรับ score
        self.feature_mean_ = self.feature_std_ = None
        self.feature_center_ = self.feature_scale_ = None

    # helper ภายในสำหรับเตรียมภาพและสร้างแผนที่คุณลักษณะ ใช้ร่วมกันใน fit/score
    def _features(self, img):
        # รับเฉพาะภาพเทา 256 x 256 หรือ RGB ขนาด 256 x 256 x 3
        # ไม่ resize ให้ในฟังก์ชันนี้ และไม่รับ RGBA หรือ (256,256,1)
        if not isinstance(img, np.ndarray) or img.shape not in ((256, 256), (256, 256, 3)):
            raise ValueError("image must be a 256x256 RGB or grayscale NumPy array")
        # รับ uint8 หรือ floating point ไม่รับ integer อื่นหรือ complex
        if img.dtype != np.uint8 and img.dtype.kind != "f":
            raise ValueError("image must be uint8 or floating point")
        # ภาพจาก cv2.imread เป็น BGR ต้องแปลงเป็น RGB ก่อนส่งเข้าเมธอดนี้
        # ตรวจ finite หลังแปลงเทา เพราะค่าที่ใช้คำนวณจริงต้องไม่มี NaN/inf
        gray = to_gray_float(img)
        if not np.isfinite(gray).all():
            raise ValueError("image must contain only finite values")
        # ลดพื้นหลังแสงที่เปลี่ยนช้า โดยใช้ helper เดียวกับส่วนอื่นของโปรเจกต์
        # การลบพื้นหลังอาจลดความต่างของรอยกว้างที่เปลี่ยนช้าได้เช่นกัน
        # เปิด/ปิดตาม preprocessing ที่ใช้จริง และใช้เหมือนกันทั้ง Train/ภาพตรวจ
        if self.flatten:
            # ตรวจช่วงค่ากรณี float ที่มีขนาดสูงมาก ไม่ใช่ normalize ภาพทั่วไป
            magnitude = float(np.max(np.abs(gray)))
            # mean/blur ภายใน helper ใช้ float32 จึงอาจล้นเมื่อค่ามากผิดปกติ
            # สูตร flatten เป็นเชิงเส้น จึงหาร magnitude ก่อนทำแล้วคูณกลับได้
            # แปลง float64 ก่อนคูณกลับเพื่อรองรับช่วงค่าที่กว้างกว่า
            if magnitude > np.finfo(np.float32).max / gray.size:
                # Flattening is linear. Scaling protects the shared float32
                # mean/blur from overflow without changing ordinary inputs.
                gray = flatten_illumination(gray / magnitude, sigma=self.sigma).astype(np.float64) * magnitude
            else:
                gray = flatten_illumination(gray, sigma=self.sigma)
        # Float64 moments avoid cancellation for nearly uniform surfaces.
        # คำนวณ moments ด้วย float64 เพื่อลดการสูญเสียความแม่นยำ
        # โดยเฉพาะ E[I**2] - E[I]**2 ซึ่งหักค่าที่เกือบเท่ากันบนพื้นผิวเรียบ
        gray = gray.astype(np.float64)
        features = []
        # หนึ่งหน้าต่างให้สองคุณลักษณะ แต่ละแผนที่ยังมีขนาด 256 x 256
        # cv2.blur ใช้ box mean และจัดการขอบด้วย border เริ่มต้นของ OpenCV
        for width in self.local_windows:
            window = (width, width)
            # local mean m(x,y) = ผลรวมความเข้มในหน้าต่าง / จำนวนพิกเซล
            # จับการเปลี่ยนความสว่างเฉพาะบริเวณ ทั้งรอยสว่างและรอยมืด
            mean = cv2.blur(gray, window)
            # local variance = E_window[I**2] - E_window[I]**2
            # เป็นค่าเฉลี่ยแบบหาร N ไม่ใช่ sample variance ที่หาร N-1
            # maximum(...,0) กันค่าติดลบเล็กน้อยจาก floating point ก่อนถอดราก
            variance = np.maximum(cv2.blur(gray ** 2, window) - mean ** 2, 0)
            # sqrt(variance) คือ local std วัดความเปลี่ยนแปลงความเข้มในหน้าต่าง
            # ค่าสูงอาจเป็นขอบ/พื้นผิวหยาบ ค่าต่ำอาจเป็นพื้นผิวเรียบ
            # ไม่ได้แปลว่าค่าสูงเป็นรอยเสียเสมอ ต้องเทียบสถิติ Train ก่อน
            features.extend((mean, np.sqrt(variance)))
        # วางคุณลักษณะเป็นแกนสุดท้าย ผลมีรูป (256,256,F)
        # windows=(3,9) -> ช่อง [mean3,std3,mean9,std9] ไม่ใช่ช่องสี RGB
        return np.stack(features, axis=-1)

    # เรียนรู้จากภาพปกติที่ผู้เรียกเลือกให้ ไม่ใช้ label/mask ภายในฟังก์ชัน
    # รับ list, อาร์เรย์ที่วนได้ หรือ generator และวน Train เพียงครั้งเดียว
    def fit(self, good_imgs):
        """Stream pooled feature means/stds from caller-selected good Train images."""
        self.feature_mean_ = self.feature_std_ = None
        self.feature_center_ = self.feature_scale_ = None
        # สองบรรทัดก่อนหน้าล้างสถิติเดิม: fit ซ้ำคือเริ่มเรียนใหม่ ไม่ใช่สะสมต่อ
        # ถ้า fit รอบใหม่ล้มเหลว score จะใช้สถิติเก่าต่อไม่ได้
        self.training_count_ = 0
        # total สะสม mean ของแต่ละ feature; second สะสม mean(feature**2)
        # เก็บเวกเตอร์ F ค่า ไม่ต้องเก็บแผนที่ Train ทุกภาพสำหรับ baseline
        total = np.zeros(2 * len(self.local_windows), dtype=np.float64)
        second = np.zeros_like(total)
        count = 0
        # robust เก็บตัวอย่างคุณลักษณะบางตำแหน่งจากแต่ละภาพไว้หา median/MAD
        # จึงยังใช้หน่วยความจำเพิ่มตามจำนวนภาพ แต่ไม่เก็บทุกพิกเซลของ Train
        samples = []
        for img in good_imgs:
            features = self._features(img)
            # เฉลี่ยแกนสูง/กว้าง เหลือเวกเตอร์คุณลักษณะ F ค่า แล้วสะสมข้ามภาพ
            # ทุกภาพมีขนาดเท่ากัน การเฉลี่ย mean รายภาพจึงเท่ากับ mean รวม
            total += features.mean(axis=(0, 1))
            # สะสม second moment ของ feature ไม่ใช่ความแปรปรวนในหน้าต่างรอบใหม่
            # ใช้ร่วมกับ total เพื่อคำนวณ feature_std_ หลังอ่าน Train ครบ
            second += np.mean(features ** 2, axis=(0, 1))
            if self.variant == "robust":
                # Sample interior pixels evenly; no random seed or full Train stack.
                # robust ตัดขอบตามรัศมีหน้าต่างใหญ่สุด ให้ตัวอย่าง local features
                # ไม่ใช้พิกเซลขอบที่ต้องพึ่งการขยายขอบของ box blur
                # ขอบนี้อิง local_windows ไม่ได้ครอบคลุมระยะรองรับ Gaussian flatten ทั้งหมด
                margin = max(self.local_windows) // 2
                interior = features[margin:256 - margin, margin:256 - margin]
                # หน้าต่างใหญ่เกินไปจนด้านในว่างจะไม่มีข้อมูล calibrate จึงแจ้ง error
                if not interior.size:
                    raise ValueError("local_windows leave no interior feature samples")
                # เปลี่ยนจาก (H,W,F) เป็น (จำนวนตำแหน่ง,F) โดยยังเก็บทุก feature ต่อจุด
                flat = interior.reshape(-1, features.shape[-1])
                # เลือกไม่เกิน 1024 ตำแหน่งต่อภาพ กระจายตามดัชนีหลัง flatten
                # ไม่สุ่ม จึงได้ผลซ้ำเดิมเมื่อภาพและพารามิเตอร์เหมือนเดิม
                ids = np.linspace(0, len(flat) - 1, min(len(flat), 1024), dtype=int)
                samples.append(flat[ids])
            count += 1
        # Train ว่างเรียนรู้ไม่ได้ และสถานะสถิติยังไม่พร้อมให้ score ใช้งาน
        if not count:
            raise ValueError("good_imgs must contain at least one good training image")
        # ค่าเฉลี่ยปกติของแต่ละ feature รวมทุกตำแหน่งและทุกภาพ Train
        mean = total / count
        if self.variant == "robust":
            # รวมตัวอย่างทุกภาพเป็น (จำนวนตำแหน่งที่เลือกทั้งหมด,F)
            # Tile robust ใช้ค่าคุณลักษณะโดยตรง ไม่ได้แปลง log-energy แบบ Wavelet
            values = np.concatenate(samples)
            # center_j = median ของ feature j จากตัวอย่าง Train
            # median ทนค่าผิดกลุ่มได้มากกว่า mean แต่ไม่ได้กำจัดปัญหาข้อมูล Train ทุกกรณี
            self.feature_center_ = np.median(values, axis=0)
            # MAD_j = median(abs(feature_j-center_j))
            # scale_j = max(1.4826*MAD_j,eps) เพื่อไม่ให้สเกลเป็นศูนย์
            # ตัวคูณ 1.4826 ปรับสเกลเมื่อเทียบกับ Gaussian ไม่ยืนยันว่าข้อมูลเป็น Gaussian
            self.feature_scale_ = np.maximum(1.4826 * np.median(np.abs(values - self.feature_center_), axis=0), self.eps)
        self.feature_mean_ = mean
        # Train std ต่อ feature = sqrt(E[feature**2] - E[feature]**2)
        # รวมทั้งความต่างระหว่างตำแหน่งและภาพ ไม่ใช่ std ของค่าเฉลี่ยรายภาพอย่างเดียว
        # ทั้งสอง variant เก็บ mean/std แต่ robust ใช้ center/scale ในการให้คะแนน
        self.feature_std_ = np.sqrt(np.maximum(second / count - mean ** 2, 0))
        self.training_count_ = count
        # คืนออบเจ็กต์เดิมเพื่อเขียน model = Tile(...).fit(good_images) ได้
        return self

    # ตรวจภาพหนึ่งภาพโดยใช้สถิติ Train เดิม ไม่มีการเรียนรู้เพิ่มจากภาพที่จะตรวจ
    def score(self, img) -> np.ndarray:
        """Mean absolute feature deviation in fixed Train-standard-deviation units."""
        # ต้อง fit สำเร็จก่อน รวมถึงหลังจากที่พยายาม fit ใหม่แล้วล้มเหลว
        if self.feature_mean_ is None:
            raise RuntimeError("fit(good_imgs) must succeed before score(img)")
        # baseline เลือก mean/std; robust เลือก median/สเกล MAD ที่ calibrate ไว้
        # baseline จำกัด std ด้วย eps ที่นี่ ส่วน robust จำกัดไว้ตั้งแต่ fit
        center = self.feature_center_ if self.variant == "robust" else self.feature_mean_
        spread = self.feature_scale_ if self.variant == "robust" else np.maximum(self.feature_std_, self.eps)
        # NumPy broadcasting ขยายเวกเตอร์ (F,) ให้เทียบกับทุกตำแหน่ง (256,256,F)
        # ต่อ feature: d_j(x,y) = abs(feature_j(x,y)-center_j) / spread_j
        # abs ทำให้ทั้งสว่าง/มืด และหยาบ/เรียบที่ต่างจากปกติให้คะแนนสูงได้
        # คะแนนรวม = (d_1 + ... + d_F)/F จึงคืนแผนที่ (256,256)
        # แต่ละ feature มีน้ำหนักเท่ากันหลังปรับสเกลด้วยสถิติ Train
        # หลายหน้าต่างใช้การเฉลี่ย ไม่ใช่เลือกค่าสูงสุดของแต่ละหน้าต่าง
        # ตัวอย่าง F=2 และ d_mean=4,d_std=2 จะได้คะแนน (4+2)/2 = 3
        deviation = (np.abs(self._features(img) - center) / spread).mean(axis=-1)
        # จำกัดเฉพาะค่าที่เกินช่วง float32 แล้วแปลง dtype สำหรับขั้นตอนปลายทาง
        # ไม่ normalize แต่ละภาพเป็น 0..1 คะแนนจึงยังเทียบสเกลกันได้ภายใต้โมเดลเดิม
        # ไม่ได้ตัดสินภาพเสีย/ปกติในบรรทัดนี้ ต้องเลือก threshold ภายนอก
        return np.minimum(deviation, np.finfo(np.float32).max).astype(np.float32)


# คลาสชื่อ Tile ที่ runner เรียก สืบทอด fit/score จาก Method ทั้งหมด
class Tile(Method):
    """Named method for the team runner, with the Val-selected 15x15 window."""

    def __init__(self, **params):
        # ใช้หน้าต่าง 15 เฉพาะเมื่อผู้เรียกไม่กำหนด local_window
        # Tile(local_window=9) จึงยังตรงกับค่าเริ่มต้นเดิมของ Method
        # หากส่ง local_windows มาด้วย รายการนั้นเป็นตัวกำหนดหน้าต่างที่ใช้จริง
        # ค่า 15 คัดเลือกไว้ในต้นฉบับจาก Val diagnostics ไม่ได้ค้นหาอัตโนมัติใน fit
        params.setdefault("local_window", 15)
        super().__init__(**params)


# factory สำหรับสร้าง Tile ตามหมวด โดยส่งพารามิเตอร์ต่อไปยัง Tile
# for_category("tile") เทียบเท่า Tile(); หมวดอื่นจะเกิด ValueError
# สูตรเดิมใช้ for_category("tile",local_window=9) หรือ Method()
def for_category(category, **params):
    """Val-selected 15x15 window, original mean/std calibration, unless overridden.

    Original Tile: for_category('tile', local_window=9), or Method().
    Robust calibration and multiple windows remain experimental.
    """
    if category == "tile":
        return Tile(**params)
    raise ValueError(f"Tile is not used for {category!r}; it covers tile")
