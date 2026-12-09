
import csv
import json
import os
import tkinter as tk
from tkinter import messagebox

import cv2
import requests
import threading
import time
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Vùng ROI lưu lại giữa các lần mở chương trình
ROI_FILE = os.path.join(BASE_DIR, "roi.json")

# Các vùng (đều là hình chữ nhật, lưu toạ độ chuẩn hoá 0..1):
#   ROI      : chỉ để ghi unit TRONG hay NGOÀI ROI.
#   Init_Zone: unit XUẤT HIỆN trong vùng này mới được cấp mã + theo dõi
#              (xem INIT_ZONE_FILE ở phần UNIT bên dưới).
#   In_Zone  : vùng làm việc. NGOÀI vùng này tô đen, và CHỈ tách unit có
#              tâm nằm trong In_Zone.
#   Out_Zone : vùng bị tô ĐEN (bên trong nó), vật có tâm ở đây bị bỏ qua.
IN_ZONE_FILE = os.path.join(BASE_DIR, "in_zone.json")
# Package_Zone: vật có tâm nằm trong vùng này vẽ màu XANH DƯƠNG
PACKAGE_ZONE_FILE = os.path.join(BASE_DIR, "package_zone.json")
COLOR_PACKAGE = (255, 80, 0)       # xanh dương (BGR)
OUT_ZONE_FILE = os.path.join(BASE_DIR, "out_zone_black.json")
COLOR_IN_ZONE = (200, 200, 200)    # xám nhạt - viền In_Zone
COLOR_OUT_ZONE = (60, 60, 200)     # đỏ sẫm - viền Out_Zone

# Bản cũ lưu vùng làm việc (nay là In_Zone) ở out_zone.json -> đổi tên 1 lần
_OLD_ZONE_FILE = os.path.join(BASE_DIR, "out_zone.json")
if os.path.exists(_OLD_ZONE_FILE) and not os.path.exists(IN_ZONE_FILE):
    try:
        os.replace(_OLD_ZONE_FILE, IN_ZONE_FILE)
    except OSError:
        pass

# Lọc tay người theo màu da: điểm ảnh lọt CẢ 2 ngưỡng YCrCb và HSV = da.
# Đỏ tươi / cam đậm có Cr cao hơn hoặc S cao hơn da nên phần lớn không bị
# lọc nhầm. Da quá tối / quá sáng, hoặc đeo găng thì không lọc được.
SKIN_YCRCB = ((0, 135, 85), (255, 175, 135))         # (Y, Cr, Cb)
SKIN_HSV = (((0, 25, 50), (25, 180, 255)),          # H đỏ-cam
            ((165, 25, 50), (179, 180, 255)))       # H vắt qua 0
SKIN_GROW_PX = 7   # nở mask da để ăn cả viền tay

# Màu BGR
COLOR_IN_ROI = (0, 200, 0)     # xanh lá
COLOR_OUT_ROI = (0, 0, 255)    # đỏ
COLOR_ROI = (255, 200, 0)      # xanh dương nhạt - viền vùng ROI


def direction_text(dx, dy):
    """Vector (dx, dy) trên ảnh -> 'sang phải', 'lên trên - trái'..."""

    import math
    ang = math.degrees(math.atan2(-dy, dx)) % 360   # y ảnh hướng xuống
    names = ["sang phải", "lên trên - phải", "lên trên", "lên trên - trái",
             "sang trái", "xuống dưới - trái", "xuống dưới",
             "xuống dưới - phải"]
    return names[int((ang + 22.5) // 45) % 8]


def rotate_csv_if_header_changed(path, header):
    """File CSV cũ khác cột (phiên bản trước) -> đổi tên để giữ lại,
    ghi file mới với cột mới."""

    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        first = f.readline().strip()
    if first != ",".join(header):
        stem, ext = os.path.splitext(path)
        os.replace(path, f"{stem}_cu_{time.strftime('%Y%m%d_%H%M%S')}{ext}")

# "center": tâm vật thể nằm trong ROI là tính "trong"
# "full"  : cả khung vật thể phải nằm trọn trong ROI
ROI_MODE = "center"


def roi_to_pixels(roi, w, h):

    if roi is None:
        return None

    x1, y1, x2, y2 = roi
    return int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)


def box_in_roi(box, roi):

    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = roi

    if ROI_MODE == "full":
        return x1 >= rx1 and y1 >= ry1 and x2 <= rx2 and y2 <= ry2

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return rx1 <= cx <= rx2 and ry1 <= cy <= ry2


def point_in_rect(p, r):
    return r is not None and r[0] <= p[0] <= r[2] and r[1] <= p[1] <= r[3]


def black_out_rect(frame, rect_px):
    """Bản sao frame, phần BÊN TRONG rect tô đen. None -> giữ nguyên."""

    if rect_px is None:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in rect_px)
    x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
    x2, y2 = max(x1, min(w, x2)), max(y1, min(h, y2))
    out = frame.copy()
    out[y1:y2, x1:x2] = 0
    return out


def mask_outside_roi(frame, roi_px):
    """Bản sao frame, phần ngoài ROI tô đen. roi_px None -> giữ nguyên."""

    if roi_px is None:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in roi_px)
    x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
    x2, y2 = max(x1, min(w, x2)), max(y1, min(h, y2))
    out = np.zeros_like(frame)
    out[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
    return out


def skin_mask(bgr):
    """Mask (uint8 0/255) các điểm ảnh màu da người."""

    ycc = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb),
                      np.array(SKIN_YCRCB[0], np.uint8),
                      np.array(SKIN_YCRCB[1], np.uint8))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hm = None
    for lo, hi in SKIN_HSV:
        r = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        hm = r if hm is None else cv2.bitwise_or(hm, r)
    m = cv2.bitwise_and(ycc, hm)
    # Bỏ đốm lẻ rồi nở ra để phủ cả viền tay
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if SKIN_GROW_PX > 0:
        k = np.ones((SKIN_GROW_PX, SKIN_GROW_PX), np.uint8)
        m = cv2.dilate(m, k)
    return m


# ---------- Ảnh nền: thay tay + bóng bằng nền trước khi threshold ----------

BG_FILE = os.path.join(BASE_DIR, "background.png")

# Điểm ảnh là BÓNG nếu so với ảnh nền cùng chỗ: tối đi còn 35%..92% độ
# sáng, độ bão hoà lệch <= 60, và Hue lệch <= 20 (nền xám thì bỏ qua Hue).
SHADOW_V = (0.35, 0.92)
SHADOW_S = 60
SHADOW_H = 20
SHADOW_GRAY_S = 40   # S < 40 = xám, Hue không có nghĩa


class BackgroundModel:
    """Ảnh nền học lúc bàn / băng tải TRỐNG (trung bình vài frame).
    Dùng để: điểm ảnh tay (màu da) và bóng đổ được THAY BẰNG NỀN trước khi
    threshold -> tay, bóng có ngưỡng giống hệt nền, không lọt ra trắng.
    Lưu ra background.png để lần sau dùng lại."""

    LEARN_FRAMES = 20

    def __init__(self, path=BG_FILE):
        self.path = path
        self.bg = None
        self._cache = {}
        self._acc = None
        self._n = 0
        self._left = 0
        try:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            self.bg = img
        except (OSError, ValueError):
            pass

    @property
    def ready(self):
        return self.bg is not None

    @property
    def learning(self):
        return self._left > 0

    def start_learning(self):
        self._acc, self._n, self._left = None, 0, self.LEARN_FRAMES

    def add(self, frame):
        """Gom frame khi đang học. Trả về True khi vừa học xong."""

        if not self.learning:
            return False
        f = frame.astype(np.float32)
        if self._acc is None or self._acc.shape != f.shape:
            self._acc, self._n = np.zeros_like(f), 0
        self._acc += f
        self._n += 1
        self._left -= 1
        if self._left:
            return False
        bg = np.clip(self._acc / self._n, 0, 255).astype(np.uint8)
        self._acc = None
        self.bg, self._cache = bg, {}   # gán 1 lần -> luồng khác đọc an toàn
        ok, png = cv2.imencode(".png", bg)
        if ok:
            png.tofile(self.path)
        return True

    def clear(self):
        self.bg, self._cache, self._left = None, {}, 0
        if os.path.exists(self.path):
            os.remove(self.path)

    def get(self, shape):
        """Ảnh nền cỡ (h, w) của shape, hoặc None nếu chưa học."""

        bg = self.bg
        if bg is None:
            return None
        h, w = shape[:2]
        key = (id(bg), h, w)
        out = self._cache.get(key)
        if out is None:
            out = (bg if bg.shape[:2] == (h, w)
                   else cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA))
            self._cache = {key: out}
        return out


def shadow_mask(img, bg):
    """Mask (0/255) điểm ảnh là bóng đổ lên nền (so với ảnh nền bg)."""

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hb = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV).astype(np.float32)
    ratio = hsv[..., 2] / (hb[..., 2] + 1.0)
    ds = np.abs(hsv[..., 1] - hb[..., 1])
    dh = np.abs(hsv[..., 0] - hb[..., 0])
    dh = np.minimum(dh, 180 - dh)
    gray = (hb[..., 1] < SHADOW_GRAY_S) | (hsv[..., 1] < SHADOW_GRAY_S)
    m = ((ratio >= SHADOW_V[0]) & (ratio <= SHADOW_V[1])
         & (ds <= SHADOW_S) & ((dh <= SHADOW_H) | gray))
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def clean_image(img, bg, hide_skin, remove_shadow):
    """Thay điểm ảnh tay (màu da) và bóng bằng ảnh nền bg -> threshold coi
    chúng như nền. Chưa có nền: tay tô đen, không bỏ được bóng."""

    repl = None
    if hide_skin:
        repl = skin_mask(img)
    if remove_shadow and bg is not None:
        sm = shadow_mask(img, bg)
        repl = sm if repl is None else cv2.bitwise_or(repl, sm)
    if repl is None or not repl.any():
        return img
    out = img.copy()
    sel = repl > 0
    out[sel] = bg[sel] if bg is not None else 0
    return out


def load_roi(path=ROI_FILE):

    try:
        with open(path, encoding="utf-8") as f:
            roi = json.load(f)
        if isinstance(roi, list) and len(roi) == 4:
            return tuple(float(v) for v in roi)
    except (OSError, ValueError):
        pass
    return None


def save_roi(roi, path=ROI_FILE):

    if roi is None:
        if os.path.exists(path):
            os.remove(path)
        return

    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(roi), f)


def fit_to_display(frame, max_w, max_h):
    """Thu nhỏ frame vừa khung (luôn trả về bản sao). Trả về (img, scale)."""

    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)

    if scale < 1.0:
        img = cv2.resize(
            frame,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_LINEAR
        )
    else:
        img = frame.copy()

    return img, scale


def to_photo(img):
    """BGR -> tk.PhotoImage qua PPM (không nén).
    Encode + Tk đọc ~6 ms, so với PNG ~35 ms. Không cần Pillow."""

    ok, ppm = cv2.imencode(".ppm", img)
    if not ok:
        return None
    return tk.PhotoImage(data=ppm.tobytes(), format="ppm")


def draw_label(img, x1, y1, text, color, text_color=(255, 255, 255)):

    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty = max(y1, th + base + 2)
    cv2.rectangle(img, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
    cv2.putText(
        img, text, (x1 + 2, ty - base),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA
    )


def draw_dashed_rect(img, p1, p2, color, dash=8, thickness=2):

    (x1, y1), (x2, y2) = p1, p2
    for x in range(x1, x2, dash * 2):
        xe = min(x + dash, x2)
        cv2.line(img, (x, y1), (xe, y1), color, thickness)
        cv2.line(img, (x, y2), (xe, y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        ye = min(y + dash, y2)
        cv2.line(img, (x1, y), (x1, ye), color, thickness)
        cv2.line(img, (x2, y), (x2, ye), color, thickness)

class IPPhoneCamera:

    def __init__(self, url):

        self.url = url

        self.latest_jpeg = None
        self.lock = threading.Lock()

        self.running = False
        self.thread = None

        self.received_frames = 0
        self.last_frame_time = 0

    def start(self):

        self.running = True

        self.thread = threading.Thread(
            target=self._reader,
            daemon=True
        )

        self.thread.start()

    def _reader(self):

        while self.running:

            try:
                with requests.get(
                    self.url,
                    stream=True,
                    timeout=(3, 5)
                ) as response:

                    response.raise_for_status()

                    buffer = bytearray()
                    # Vị trí đã quét tìm cuối JPEG -> không quét lại từ đầu
                    scan_pos = 2

                    # Chunk lớn: ít vòng lặp Python hơn, đọc kịp luồng
                    # MJPEG -> không bị dồn hình trong TCP (gây trễ tăng dần)
                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):

                        if not self.running:
                            break

                        if not chunk:
                            continue

                        buffer.extend(chunk)

                        while True:

                            start = buffer.find(b'\xff\xd8')

                            if start < 0:
                                # Giữ byte cuối phòng khi marker bị cắt đôi
                                del buffer[:-1]
                                scan_pos = 2
                                break

                            if start > 0:
                                del buffer[:start]
                                scan_pos = 2

                            end = buffer.find(b'\xff\xd9', scan_pos)

                            if end < 0:
                                # JPEG chưa đủ, lần sau quét tiếp từ đây
                                scan_pos = max(2, len(buffer) - 1)
                                break

                            jpeg = bytes(buffer[:end + 2])

                            del buffer[:end + 2]
                            scan_pos = 2

                            # Ghi đè frame cũ
                            with self.lock:
                                self.latest_jpeg = jpeg
                                self.received_frames += 1
                                self.last_frame_time = time.time()

            except Exception as e:

                print("Camera reconnect:", e)
                time.sleep(1)

    DECODE_FLAGS = {
        1: cv2.IMREAD_COLOR,
        2: cv2.IMREAD_REDUCED_COLOR_2,
        4: cv2.IMREAD_REDUCED_COLOR_4,
    }

    def get_frame(self, reduce=1):
        """reduce=2/4: giải mã thẳng ở 1/2, 1/4 kích thước (nhanh hơn nhiều,
        dùng cho hiển thị + nhận diện). Chụp mẫu train dùng reduce=1."""

        with self.lock:
            jpeg = self.latest_jpeg

        if jpeg is None:
            return None

        arr = np.frombuffer(jpeg, dtype=np.uint8)

        frame = cv2.imdecode(
            arr,
            self.DECODE_FLAGS.get(reduce, cv2.IMREAD_COLOR)
        )

        return frame

    def stop(self, wait=True):

        self.running = False

        if wait and self.thread:
            self.thread.join(timeout=3)



# =====================================================================
#  UNIT: học màu -> tăng tương phản -> threshold -> tracking
# =====================================================================
#
# 1) "Chụp Unit": chụp 1 ảnh, kéo khung quanh unit -> học MÀU của unit
#    (Lab, vài tâm màu nếu unit nhiều màu).
# 2) Mỗi frame: chấm điểm từng điểm ảnh "giống màu unit" (0..1). Dùng điểm
#    này để TĂNG TƯƠNG PHẢN: unit giữ nét + tăng tương phản (CLAHE), môi
#    trường bị làm mờ + xám + tối đi -> unit nổi bật.
# 3) Threshold ảnh điểm giống màu -> tách unit khỏi môi trường -> contour
#    -> toạ độ tâm (moment) + khung.
# 4) Init_Zone: unit xuất hiện trong Init_Zone (đủ CONFIRM_FRAMES frame
#    liên tiếp) -> cấp mã UNIT-xxxx, đánh dấu tâm (+ xanh dương) rồi
#    TRACKING (Kalman vận tốc không đổi + ghép gần nhất) theo unit đó đi
#    khắp khung hình, kể cả khi đã ra khỏi Init_Zone.

UNIT_FILE = os.path.join(BASE_DIR, "unit_model.json")
INIT_ZONE_FILE = os.path.join(BASE_DIR, "init_zone.json")

COLOR_INIT_ZONE = (255, 120, 0)    # xanh dương - viền Init_Zone
COLOR_UNIT_CENTER = (255, 0, 0)    # xanh dương - dấu + tâm unit
COLOR_BLOB = (0, 200, 255)         # vàng cam - mảng threshold chưa theo dõi

# Line A / B / C: unit đi QUA line rồi BIẾN MẤT -> ghi vào Case của line
# đi qua CUỐI CÙNG. Lưu 2 đầu mút (x1, y1, x2, y2) chuẩn hoá 0..1.
CASES = ("A", "B", "C")
LINE_FILES = {c: os.path.join(BASE_DIR, f"line_{c.lower()}.json")
              for c in CASES}
LINE_COLORS = {"A": (0, 0, 255),       # đỏ
               "B": (0, 200, 0),       # xanh lá
               "C": (255, 0, 255)}     # tím
CASES_CSV = os.path.join(BASE_DIR, "cases.csv")
# Unit mất dấu ngay sát line (chưa kịp thấy nó qua hẳn): nối thêm quãng
# đi dự đoán ~1 bước frame (x1.5) theo vận tốc để xét có qua line không.
# Không dự đoán xa hơn: unit biến mất TRƯỚC line không bị tính là đã qua.
CROSS_EXTRAPOLATE_STEPS = 1.5


def segments_cross(p, q, a, b):
    """Đoạn p->q có cắt đoạn a->b không."""

    def side(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    d1, d2 = side(a, b, p), side(a, b, q)
    d3, d4 = side(p, q, a), side(p, q, b)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0) and d1 != d2

PROC_SIZE = 640                    # xử lý ở cạnh dài 640 px cho nhanh
DEFAULT_THRESHOLD = 128            # ngưỡng trên ảnh "giống màu unit" 0..255


class UnitModel:
    """Màu của Unit (không gian Lab của OpenCV, 0..255).

    Điểm giống màu = exp(-d²/2), d = khoảng cách tới tâm màu gần nhất chia
    cho độ lệch chuẩn của cụm màu đó. L (độ sáng) được nới rộng hơn a/b
    (màu) vì ánh sáng / bóng thay đổi độ sáng nhiều hơn màu."""

    INNER = 0.6        # chỉ học 60% giữa khung (tránh lẫn nền ở viền)
    MAX_COLORS = 3     # unit nhiều màu: tối đa 3 tâm màu
    MIN_SHARE = 0.12   # cụm màu < 12% điểm ảnh -> bỏ (nhiễu, chữ in...)
    SIG_L_K, SIG_AB_K = 2.5, 2.0       # nhân độ lệch chuẩn
    SIG_L_MIN, SIG_AB_MIN = 18.0, 5.0  # độ lệch tối thiểu

    def __init__(self, centers, sigmas, area_ratio=0.0, desc=""):
        self.centers = np.asarray(centers, np.float32).reshape(-1, 3)
        self.sigmas = np.asarray(sigmas, np.float32).reshape(-1, 3)
        # Diện tích unit (sau threshold) / diện tích khung hình
        self.area_ratio = float(area_ratio)
        self.desc = desc

    DARK_L = 128   # độ sáng L (0..255) trung bình dưới mức này = unit tông tối

    @property
    def lightness(self):
        """Độ sáng trung bình các màu của unit (L của Lab, 0..255)."""
        return float(self.centers[:, 0].mean())

    @property
    def dark(self):
        return self.lightness < self.DARK_L

    @classmethod
    def learn(cls, frame, box):
        """Học màu từ phần giữa khung `box` (px của frame). None nếu khung
        quá nhỏ."""

        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, min(fw, x1)), max(0, min(fh, y1))
        x2, y2 = max(0, min(fw, x2)), max(0, min(fh, y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            return None

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix1, ix2 = int(cx - bw * cls.INNER / 2), int(cx + bw * cls.INNER / 2)
        iy1, iy2 = int(cy - bh * cls.INNER / 2), int(cy + bh * cls.INNER / 2)
        crop = cv2.medianBlur(frame[iy1:iy2, ix1:ix2], 3)
        px = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).reshape(-1, 3)
        px = px.astype(np.float32)

        k = max(1, min(cls.MAX_COLORS, len(px) // 50))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, labels, centers = cv2.kmeans(px, k, None, crit, 3,
                                        cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()

        keep_c, keep_s, shares = [], [], []
        for i in range(k):
            sel = px[labels == i]
            share = len(sel) / len(px)
            if share < cls.MIN_SHARE:
                continue
            std = sel.std(axis=0)
            keep_c.append(centers[i])
            keep_s.append((max(cls.SIG_L_MIN, std[0] * cls.SIG_L_K),
                           max(cls.SIG_AB_MIN, std[1] * cls.SIG_AB_K),
                           max(cls.SIG_AB_MIN, std[2] * cls.SIG_AB_K)))
            shares.append(share)
        if not keep_c:
            return None

        desc = " | ".join(
            f"Lab({c[0]:.0f},{c[1] - 128:+.0f},{c[2] - 128:+.0f}) {s:.0%}"
            for c, s in zip(keep_c, shares))
        # area_ratio tạm = 60% khung; calibrate() đo lại cho đúng
        return cls(keep_c, keep_s, 0.6 * bw * bh / (fw * fh), desc)

    def similarity(self, img):
        """Ảnh BGR -> điểm giống màu unit (float32 0..1, cỡ như img)."""

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
        best = None
        for c, s in zip(self.centers, self.sigmas):
            d = (lab - c) / s
            d2 = (d * d).sum(axis=2)
            best = d2 if best is None else np.minimum(best, d2)
        return np.exp(-0.5 * best)

    def calibrate(self, frame, box, threshold):
        """Chạy thử tách unit trên chính ảnh chụp: đo diện tích unit sau
        threshold và tỉ lệ môi trường bị lọt ngưỡng. Trả về (đã tách được,
        tỉ lệ lọt ngưỡng ngoài khung)."""

        small, f = resize_for_proc(frame)
        sim = self.similarity(small)
        mask, blobs = segment_units(sim, threshold)
        bx1, by1, bx2, by2 = (v * f for v in box)
        inside = [b for b in blobs
                  if bx1 <= b["c"][0] <= bx2 and by1 <= b["c"][1] <= by2]
        area = sum(b["area"] for b in inside)
        sh, sw = mask.shape[:2]
        found = area > 0.1 * (bx2 - bx1) * (by2 - by1)
        if found:
            self.area_ratio = area / (sw * sh)

        out = mask.copy()
        out[int(by1):int(by2) + 1, int(bx1):int(bx2) + 1] = 0
        rest = sw * sh - (bx2 - bx1) * (by2 - by1)
        leak = cv2.countNonZero(out) / max(rest, 1)
        return found, leak

    def to_dict(self):
        return {"centers": self.centers.tolist(),
                "sigmas": self.sigmas.tolist(),
                "area_ratio": self.area_ratio, "desc": self.desc}

    def save(self, path=UNIT_FILE):
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(self.to_dict(), fp, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path=UNIT_FILE):
        try:
            with open(path, encoding="utf-8") as fp:
                d = json.load(fp)
            return cls(d["centers"], d["sigmas"], d.get("area_ratio", 0.0),
                       d.get("desc", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return None


def resize_for_proc(img):
    """Thu nhỏ để cạnh dài <= PROC_SIZE. Trả về (ảnh, hệ số f)."""

    h, w = img.shape[:2]
    f = min(1.0, PROC_SIZE / max(h, w))
    if f < 1.0:
        img = cv2.resize(img, (int(w * f), int(h * f)),
                         interpolation=cv2.INTER_AREA)
    return img, f


def enhance_unit(img, sim, dark_unit=False):
    """Làm unit nổi bật theo điểm giống màu `sim` (0..1):
    - unit: tăng tương phản (CLAHE trên kênh sáng L) + tăng bão hoà
    - môi trường: làm mờ (Gaussian), giảm màu, và đẩy độ sáng NGƯỢC tông
      với unit: unit tối -> nền sáng lên, unit sáng -> nền tối đi.
      Unit cũng được đẩy thêm về tông của nó để tách hẳn khỏi nền."""

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    if dark_unit:
        l = cv2.convertScaleAbs(l, alpha=0.8)              # tối thêm
    else:
        l = cv2.convertScaleAbs(l, alpha=0.8, beta=0.2 * 255)   # sáng thêm
    # Tăng bão hoà: đẩy a, b ra xa 128
    a = cv2.addWeighted(a, 1.4, a, 0, -0.4 * 128)
    b = cv2.addWeighted(b, 1.4, b, 0, -0.4 * 128)
    sharp = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_Lab2BGR)

    env = cv2.GaussianBlur(img, (0, 0), 6)
    gray = cv2.cvtColor(cv2.cvtColor(env, cv2.COLOR_BGR2GRAY),
                        cv2.COLOR_GRAY2BGR)
    env = cv2.addWeighted(env, 0.3, gray, 0.7, 0).astype(np.float32)
    if dark_unit:
        env = 255 - (255 - env) * 0.4    # nền sáng lên (về phía trắng)
    else:
        env = env * 0.4                  # nền tối đi (về phía đen)

    w = cv2.GaussianBlur(sim, (0, 0), 1.5)[..., None]
    out = sharp.astype(np.float32) * w + env * (1 - w)
    return np.clip(out, 0, 255).astype(np.uint8)


def segment_units(sim, threshold, valid=None, min_area=0.0, max_area=None):
    """Threshold điểm giống màu -> tách unit khỏi môi trường.
    valid: mask 0/255 vùng được xét (In_Zone trừ Out_Zone) hoặc None.
    Trả về (mask 0/255, [blob]); blob = dict(c=(cx, cy) tâm diện tích,
    box=(x1, y1, x2, y2), area, contour) theo toạ độ của sim."""

    g = cv2.GaussianBlur((sim * 255).astype(np.uint8), (5, 5), 0)
    _, m = cv2.threshold(g, int(threshold), 255, cv2.THRESH_BINARY)
    if valid is not None:
        m = cv2.bitwise_and(m, valid)
    # Bỏ đốm lẻ, lấp lỗ (chữ in, vạch trên unit)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for cnt in contours:
        mo = cv2.moments(cnt)
        area = mo["m00"]
        if area <= 0 or area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        blobs.append({"c": (mo["m10"] / area, mo["m01"] / area),
                      "box": (x, y, x + w, y + h), "area": area,
                      "contour": cnt})
    return m, blobs


class UnitTrack:
    """1 unit đang được theo dõi: Kalman vận tốc không đổi trên tâm."""

    ACCEL = 1.5      # nhiễu quá trình (đường chéo khung / s²)
    MEAS = 0.004     # nhiễu đo (đường chéo khung)

    def __init__(self, c, box, area, now, diag):
        self.id = None              # cấp khi xác nhận (UNIT-0001...)
        self.confirmed = False
        self.diag = diag
        self.x = np.array([c[0], c[1], 0.0, 0.0])
        self.P = np.diag([1.0, 1.0, 25.0, 25.0]) * (self.MEAS * diag) ** 2
        self.t = now
        self.last_seen = now
        self.hits = 1
        self.seen_now = True
        self.raw = c
        self.lines = None           # line (px) đang xét, gán mỗi frame
        self.box = box
        self.area = area
        self.init_center = c        # tâm lúc xuất hiện trong Init_Zone
        self.path = [c]
        self.path_len = 0.0
        self.step_dt = 0.0
        self.crossed = []           # các line đã đi qua theo thứ tự
        self.last_line = None       # line đi qua cuối cùng (A/B/C)

    def check_lines(self, p, q, lines):
        """Đoạn đi p->q cắt line nào -> ghi nhận."""
        for name, ln in (lines or {}).items():
            if segments_cross(p, q, ln[:2], ln[2:]):
                self.crossed.append(name)
                self.last_line = name

    def predict(self, now):
        dt = max(1e-3, now - self.t)
        return (self.x[0] + self.x[2] * dt, self.x[1] + self.x[3] * dt)

    def update(self, c, box, area, now):
        dt = max(1e-3, now - self.t)
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                      [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = (self.ACCEL * self.diag) ** 2
        q11, q12, q22 = dt ** 4 / 4 * q, dt ** 3 / 2 * q, dt ** 2 * q
        Q = np.array([[q11, 0, q12, 0], [0, q11, 0, q12],
                      [q12, 0, q22, 0], [0, q12, 0, q22]])
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        R = np.eye(2) * (self.MEAS * self.diag) ** 2
        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + R)
        self.x = x + K @ (np.array(c) - x[:2])
        self.P = P - K @ P[:2, :]

        last = self.path[-1]
        self.check_lines(last, c, self.lines)
        self.path_len += ((c[0] - last[0]) ** 2 + (c[1] - last[1]) ** 2) ** 0.5
        self.path.append(c)
        del self.path[:-60]
        self.step_dt = min(dt, 0.2)   # khoảng thời gian giữa 2 lần thấy
        self.t = self.last_seen = now
        self.hits += 1
        self.seen_now = True
        self.raw, self.box, self.area = c, box, area

    def center(self, smooth=True):
        return (float(self.x[0]), float(self.x[1])) if smooth else self.raw


class UnitTracker:
    """Luồng nền: tăng tương phản + threshold + tracking unit.
    GUI gửi frame mới nhất (submit), lấy kết quả mới nhất (get_result)."""

    CONFIRM_FRAMES = 3   # thấy trong Init_Zone 3 frame liên tiếp -> cấp mã
    LOST_S = 1.0         # không thấy > 1 giây -> mất dấu
    GATE = 1.5           # ghép blob trong bán kính 1.5 x cỡ unit
    MIN_AREA = 0.25      # blob >= 25% diện tích unit đã học
    MAX_AREA = 6.0       # blob <= 6 lần (vài unit dính nhau vẫn nhận)

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.model = None
        self.threshold = DEFAULT_THRESHOLD
        self.smoothing = True
        self.hide_skin = True
        self.remove_shadow = True
        self.bg_model = None

        self.pending = None
        self.result = None
        self.events = []
        self.tracks = []
        self.next_id = 1
        self.reset_flag = False
        self.fps = 0.0
        self._fps_n, self._fps_t0 = 0, time.perf_counter()

        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    # ----- API cho GUI -----

    def submit(self, frame, in_zone=None, out_zone=None, init_zone=None,
               lines=None):
        """Các vùng theo px của frame (hoặc None). lines: {"A": (x1, y1,
        x2, y2) px, ...}."""
        with self.cond:
            self.pending = (frame, in_zone, out_zone, init_zone, lines)
            self.cond.notify()

    def get_result(self):
        with self.lock:
            return self.result

    def pop_events(self):
        with self.lock:
            ev, self.events = self.events, []
        return ev

    def set_model(self, model):
        with self.lock:
            self.model = model
            self.reset_flag = True
            self.result = None

    def clear(self):
        """Bỏ mọi unit đang theo dõi (đổi vùng, đổi độ phân giải...)."""
        with self.lock:
            self.reset_flag = True
            self.result = None

    def stop(self):
        with self.cond:
            self.running = False
            self.cond.notify()

    # ----- Luồng xử lý -----

    def _worker(self):
        while True:
            with self.cond:
                while self.running and self.pending is None:
                    self.cond.wait()
                if not self.running:
                    return
                job, self.pending = self.pending, None
                model = self.model
                if self.reset_flag:
                    self.tracks, self.reset_flag = [], False
            try:
                res = self._process(job, model)
            except Exception as e:   # không để luồng chết vì 1 frame lỗi
                print("UnitTracker:", e)
                continue
            with self.lock:
                if not self.reset_flag:
                    self.result = res
            self._fps_n += 1
            now = time.perf_counter()
            if now - self._fps_t0 >= 1.0:
                self.fps = self._fps_n / (now - self._fps_t0)
                self._fps_n, self._fps_t0 = 0, now

    def _process(self, job, model):
        frame, in_z, out_z, init_z, lines = job
        t0 = time.perf_counter()
        now = time.time()
        fh, fw = frame.shape[:2]
        small, f = resize_for_proc(frame)
        sh, sw = small.shape[:2]

        if model is None:
            return {"enhanced": small, "mask": np.zeros((sh, sw), np.uint8),
                    "blobs": [], "tracks": [], "ms": 0.0,
                    "size": (fw, fh), "scale": f}

        bg = self.bg_model.get(small.shape) if self.bg_model else None
        clean = clean_image(small, bg, self.hide_skin, self.remove_shadow)
        sim = model.similarity(clean)

        # Chỉ xét trong In_Zone, bỏ Out_Zone
        valid = np.full((sh, sw), 255, np.uint8)
        if in_z is not None:
            valid[:] = 0
            x1, y1, x2, y2 = (int(round(v * f)) for v in in_z)
            valid[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 255
        if out_z is not None:
            x1, y1, x2, y2 = (int(round(v * f)) for v in out_z)
            valid[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0

        unit_area = max(model.area_ratio * sw * sh, 30.0)
        mask, blobs = segment_units(
            sim, self.threshold, valid,
            min_area=self.MIN_AREA * unit_area,
            max_area=self.MAX_AREA * unit_area)

        # Toạ độ ảnh xử lý -> toạ độ frame
        for b in blobs:
            b["c"] = (b["c"][0] / f, b["c"][1] / f)
            b["box"] = tuple(v / f for v in b["box"])
            b["area"] = b["area"] / (f * f)

        enhanced = enhance_unit(small, sim, model.dark)
        unit_size = (model.area_ratio * fw * fh) ** 0.5
        tracks = self._track(blobs, now, (fw, fh), in_z, init_z, lines,
                             max(unit_size, 10.0))

        return {"enhanced": enhanced, "mask": mask, "blobs": blobs,
                "tracks": tracks, "ms": (time.perf_counter() - t0) * 1000,
                "size": (fw, fh), "scale": f}

    def _track(self, blobs, now, size, in_z, init_z, lines, unit_size):
        fw, fh = size
        diag = (fw * fw + fh * fh) ** 0.5
        gate = self.GATE * unit_size * 1.4

        for t in self.tracks:
            t.seen_now = False
            t.lines = lines

        # Ghép blob <-> unit đang theo dõi: gần vị trí dự đoán nhất trước,
        # unit đã có mã được ưu tiên hơn unit đang chờ xác nhận
        pairs = []
        for ti, t in enumerate(self.tracks):
            p = t.predict(now)
            for bi, b in enumerate(blobs):
                d = ((p[0] - b["c"][0]) ** 2 + (p[1] - b["c"][1]) ** 2) ** 0.5
                if d <= gate:
                    pairs.append((not t.confirmed, d, ti, bi))
        pairs.sort()
        used_t, used_b = set(), set()
        for _, _, ti, bi in pairs:
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            b = blobs[bi]
            self.tracks[ti].update(b["c"], b["box"], b["area"], now)
            b["tracked"] = True

        events = []
        keep = []
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                if not t.confirmed:
                    continue          # chờ xác nhận mà mất 1 frame -> bỏ
                c = t.predict(now)
                gone = (now - t.last_seen > self.LOST_S
                        or not (0 <= c[0] < fw and 0 <= c[1] < fh)
                        or (in_z is not None and not point_in_rect(c, in_z)
                            and now - t.last_seen > 0.3))
                if gone:
                    # Biến mất ngay sát line: xét thêm quãng đi dự đoán
                    r = t.raw
                    k = t.step_dt * CROSS_EXTRAPOLATE_STEPS
                    q = (r[0] + t.x[2] * k, r[1] + t.x[3] * k)
                    t.check_lines(r, q, lines)
                    events.append(self._event("lost", t, size))
                    continue
            elif not t.confirmed and t.hits >= self.CONFIRM_FRAMES:
                t.confirmed = True
                t.id = f"UNIT-{self.next_id:04d}"
                self.next_id += 1
                t.init_center = t.center(True)
                events.append(self._event("appear", t, size))
            keep.append(t)
        self.tracks = keep

        # Blob mới trong Init_Zone -> bắt đầu theo dõi (chưa có Init_Zone:
        # cả khung hình là Init_Zone)
        for bi, b in enumerate(blobs):
            if bi in used_b:
                continue
            if init_z is not None and not point_in_rect(b["c"], init_z):
                continue
            near = any(
                ((t.predict(now)[0] - b["c"][0]) ** 2
                 + (t.predict(now)[1] - b["c"][1]) ** 2) ** 0.5 < gate
                for t in self.tracks if t.confirmed)
            if near:
                continue              # mảnh vỡ của unit đang theo dõi
            self.tracks.append(UnitTrack(b["c"], b["box"], b["area"], now,
                                         diag))
            b["tracked"] = True

        if events:
            with self.lock:
                self.events.extend(events)

        # Ảnh chụp trạng thái cho GUI (không chia sẻ object đang sửa)
        out = []
        for t in self.tracks:
            if not t.confirmed:
                continue
            c = t.center(self.smoothing)
            bx1, by1, bx2, by2 = t.box
            hw, hh = (bx2 - bx1) / 2, (by2 - by1) / 2
            out.append({
                "id": t.id, "center": c, "raw": t.raw,
                "box": (c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh),
                "init_center": t.init_center,
                "path": list(t.path[-30:]),
                "seen": t.seen_now,
                "last_line": t.last_line,
            })
        return out

    @staticmethod
    def _event(kind, t, size):
        return {"kind": kind, "id": t.id, "time": time.time(),
                "center": t.center(True), "init_center": t.init_center,
                "path_px": t.path_len, "size": size,
                # Case = line đi qua cuối cùng trước khi biến mất
                "case": t.last_line, "crossed": list(t.crossed)}


def draw_units(img, res, scale, k, pkg_px=None, roi_px=None, show_blobs=True):
    """Vẽ kết quả UnitTracker lên ảnh hiển thị (đã thu nhỏ theo scale).
    k: hệ số đổi toạ độ frame -> pixel gốc camera (decode_reduce).
    Trả về list dòng chữ toạ độ."""

    if show_blobs:
        for b in res["blobs"]:
            if b.get("tracked"):
                continue
            x1, y1, x2, y2 = (int(v * scale) for v in b["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_BLOB, 1)

    lines = []
    for t in res["tracks"]:
        c = t["center"]
        in_pkg = pkg_px is not None and point_in_rect(c, pkg_px)
        inside = roi_px is None or point_in_rect(c, roi_px)
        color = (COLOR_PACKAGE if in_pkg
                 else COLOR_IN_ROI if inside else COLOR_OUT_ROI)

        # Vệt đi gần đây
        pts = [(int(x * scale), int(y * scale)) for x, y in t["path"]]
        for p, q in zip(pts, pts[1:]):
            cv2.line(img, p, q, COLOR_UNIT_CENTER, 1, cv2.LINE_AA)

        # Chỗ xuất hiện trong Init_Zone
        ic = (int(t["init_center"][0] * scale), int(t["init_center"][1] * scale))
        cv2.circle(img, ic, 4, COLOR_UNIT_CENTER, 1, cv2.LINE_AA)

        x1, y1, x2, y2 = (int(v * scale) for v in t["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color,
                      2 if t["seen"] else 1)

        # Dấu + xanh dương tại tâm unit
        p = (int(c[0] * scale), int(c[1] * scale))
        cv2.drawMarker(img, p, COLOR_UNIT_CENTER, cv2.MARKER_CROSS, 22, 3)

        X, Y = int(round(c[0] * k)), int(round(c[1] * k))
        label = f"{t['id']} ({X},{Y})" + ("" if t["seen"] else " ?")
        if t["last_line"]:
            label += f" >{t['last_line']}"   # đã qua line này
        if in_pkg:
            label += " PKG"
        draw_label(img, x1, y1, label, color)
        lines.append(f"{t['id']} ({X}, {Y})"
                     + (f" đã qua line {t['last_line']}"
                        if t["last_line"] else "")
                     + ("" if t["seen"] else " - tạm mất")
                     + (" [Package_Zone]" if in_pkg else ""))
    return lines


class UnitCaptureDialog(tk.Toplevel):
    """Ảnh vừa chụp: kéo chuột vẽ khung quanh unit -> Lưu Unit."""

    MAX_SIZE = (960, 680)

    def __init__(self, parent, frame, on_save):
        super().__init__(parent)
        self.title("Chụp Unit - kéo chuột vẽ khung quanh unit")
        self.transient(parent)
        self.grab_set()

        self.frame = frame
        self.on_save = on_save
        img, self.scale = fit_to_display(frame, *self.MAX_SIZE)
        self.photo = to_photo(img)
        self.box = None
        self.start = None

        tk.Label(
            self, anchor="w", justify=tk.LEFT,
            text=("Kéo khung ôm sát unit (chỉ unit, càng ít nền càng tốt). "
                  "Chương trình học MÀU của unit trong khung này.")
        ).pack(fill=tk.X, padx=8, pady=(8, 4))

        self.canvas = tk.Canvas(self, width=img.shape[1], height=img.shape[0],
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=8)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.rect = None
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._drag)

        bar = tk.Frame(self)
        bar.pack(fill=tk.X, padx=8, pady=8)
        self.save_btn = tk.Button(bar, text="Lưu Unit", width=12,
                                  bg="#2196f3", fg="white",
                                  state=tk.DISABLED, command=self._save)
        self.save_btn.pack(side=tk.RIGHT)
        tk.Button(bar, text="Huỷ", width=10,
                  command=self.destroy).pack(side=tk.RIGHT, padx=8)
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Return>", lambda e: self._save())

    def _clamp(self, x, y):
        return (min(max(x, 0), self.photo.width() - 1),
                min(max(y, 0), self.photo.height() - 1))

    def _press(self, e):
        self.start = self._clamp(e.x, e.y)

    def _drag(self, e):
        if not self.start:
            return
        x0, y0 = self.start
        x1, y1 = self._clamp(e.x, e.y)
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(
            x0, y0, x1, y1, outline="#00e5ff", width=2)
        if abs(x1 - x0) >= 8 and abs(y1 - y0) >= 8:
            s = self.scale
            self.box = (min(x0, x1) / s, min(y0, y1) / s,
                        max(x0, x1) / s, max(y0, y1) / s)
            self.save_btn.config(state=tk.NORMAL)

    def _save(self):
        if self.box is None:
            return
        self.destroy()
        self.on_save(self.frame, self.box)


class CameraApp:

    # Kiểm tra frame mới mỗi 10 ms (rất nhẹ); chỉ giải mã + vẽ khi có frame
    # mới. Kiểm tra thưa (33 ms) sẽ lệch nhịp với camera 30 FPS và bỏ sót frame.
    UPDATE_INTERVAL_MS = 10
    DISPLAY_SIZE = (800, 600)

    ZONE_NAMES = {"roi": "ROI", "in": "In_Zone", "out": "Out_Zone",
                  "pkg": "Package_Zone", "init": "Init_Zone",
                  "A": "Line A", "B": "Line B", "C": "Line C"}

    def __init__(self, root, default_url):

        self.root = root
        self.root.title("Phone Industrial Camera")

        self.camera = None
        self.unit_model = UnitModel.load()
        self.tracker = UnitTracker()
        self.tracker.model = self.unit_model

        # --- Hàng 1: kết nối camera ---
        controls = tk.Frame(root, padx=8, pady=8)
        controls.pack(fill=tk.X)

        tk.Label(controls, text="URL:").pack(side=tk.LEFT)

        self.url_var = tk.StringVar(value=default_url)
        self.url_entry = tk.Entry(
            controls,
            textvariable=self.url_var,
            width=40
        )
        self.url_entry.pack(side=tk.LEFT, padx=(4, 8))

        self.start_btn = tk.Button(
            controls,
            text="Start",
            width=10,
            bg="#4caf50",
            fg="white",
            command=self.start
        )
        self.start_btn.pack(side=tk.LEFT, padx=4)

        self.stop_btn = tk.Button(
            controls,
            text="Stop",
            width=10,
            bg="#f44336",
            fg="white",
            state=tk.DISABLED,
            command=self.stop
        )
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="Stopped")
        tk.Label(
            controls,
            textvariable=self.status_var
        ).pack(side=tk.LEFT, padx=12)

        # --- Hàng 2: chụp unit ---
        unit_bar = tk.Frame(root, padx=8)
        unit_bar.pack(fill=tk.X)

        self.capture_btn = tk.Button(
            unit_bar,
            text="📷 Chụp Unit",
            width=14,
            bg="#2196f3",
            fg="white",
            state=tk.DISABLED,
            command=self.capture
        )
        self.capture_btn.pack(side=tk.LEFT)

        self.unit_info_var = tk.StringVar()
        tk.Label(
            unit_bar,
            textvariable=self.unit_info_var,
            anchor="w",
            fg="#666666"
        ).pack(side=tk.LEFT, padx=12, fill=tk.X, expand=True)
        self._refresh_unit_info()

        # --- Hàng 3: theo dõi ---
        det_bar = tk.Frame(root, padx=8, pady=4)
        det_bar.pack(fill=tk.X)

        self.detect_var = tk.BooleanVar(value=self.unit_model is not None)
        tk.Checkbutton(
            det_bar,
            text="Theo dõi Unit",
            variable=self.detect_var,
            command=self._on_toggle_detect
        ).pack(side=tk.LEFT)

        tk.Label(det_bar, text="Ngưỡng:").pack(side=tk.LEFT, padx=(12, 4))
        self.thr_var = tk.IntVar(value=DEFAULT_THRESHOLD)
        tk.Scale(
            det_bar,
            from_=10,
            to=250,
            resolution=5,
            orient=tk.HORIZONTAL,
            length=150,
            variable=self.thr_var,
            command=self._on_threshold_change
        ).pack(side=tk.LEFT)

        self.smooth_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            det_bar,
            text="Làm mướt toạ độ (Kalman)",
            variable=self.smooth_var,
            command=self._on_toggle_smooth
        ).pack(side=tk.LEFT, padx=(12, 0))

        tk.Label(det_bar, text="Hiển thị:").pack(side=tk.LEFT, padx=(16, 4))
        self.view_var = tk.StringVar(value="enhance")
        for text, val in (("Gốc", "orig"), ("Tăng cường", "enhance"),
                          ("Threshold", "thresh")):
            tk.Radiobutton(
                det_bar, text=text, value=val, variable=self.view_var,
                command=self._render
            ).pack(side=tk.LEFT)

        self.show_blob_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            det_bar,
            text="Hiện mảng chưa theo dõi",
            variable=self.show_blob_var,
            command=self._render
        ).pack(side=tk.LEFT, padx=(12, 0))

        self.detect_info_var = tk.StringVar(value="")
        tk.Label(
            root,
            textvariable=self.detect_info_var,
            anchor="w",
            justify=tk.LEFT,
            padx=8
        ).pack(fill=tk.X)

        # --- Hàng 4: các vùng ---
        zone_bar = tk.Frame(root, padx=8)
        zone_bar.pack(fill=tk.X, pady=(0, 4))

        self.zone_btns = {}
        for key, width, pad in (("roi", 8, 0), ("init", 10, 12),
                                ("in", 9, 12), ("out", 10, 12),
                                ("pkg", 14, 12)):
            name = self.ZONE_NAMES[key]
            btn = tk.Button(
                zone_bar,
                text=f"Vẽ {name}",
                width=width,
                command=lambda k=key: self.begin_roi(k)
            )
            btn.pack(side=tk.LEFT, padx=(pad, 4))
            self.zone_btns[key] = btn
            tk.Button(
                zone_bar,
                text="Xoá",
                width=4,
                command=lambda k=key: self.set_zone(k, None)
            ).pack(side=tk.LEFT)

        self.roi_mask_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            zone_bar,
            text="Tô đen (ngoài In_Zone, trong Out_Zone)",
            variable=self.roi_mask_var,
            command=self._on_toggle_roi_mask
        ).pack(side=tk.LEFT, padx=(12, 0))

        # --- Hàng 4b: Line A / B / C (kéo chuột từ đầu này tới đầu kia) ---
        line_bar = tk.Frame(root, padx=8)
        line_bar.pack(fill=tk.X, pady=(0, 4))
        for i, key in enumerate(CASES):
            b, g, r = LINE_COLORS[key]
            btn = tk.Button(
                line_bar,
                text=f"Vẽ Line {key}",
                width=10,
                fg=f"#{r:02x}{g:02x}{b:02x}",
                command=lambda k=key: self.begin_roi(k)
            )
            btn.pack(side=tk.LEFT, padx=(12 if i else 0, 4))
            self.zone_btns[key] = btn
            tk.Button(
                line_bar,
                text="Xoá",
                width=4,
                command=lambda k=key: self.set_zone(k, None)
            ).pack(side=tk.LEFT)
        tk.Label(
            line_bar, fg="#666666",
            text="Unit đi qua line rồi biến mất -> vào Case của line "
                 "đi qua cuối cùng"
        ).pack(side=tk.LEFT, padx=12)

        # --- Hàng 5: lọc tay / bóng ---
        color_bar = tk.Frame(root, padx=8)
        color_bar.pack(fill=tk.X, pady=(0, 4))

        self.skin_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            color_bar,
            text="Tay → nền",
            variable=self.skin_var,
            command=self._on_toggle_filters
        ).pack(side=tk.LEFT)

        self.shadow_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            color_bar,
            text="Bỏ bóng",
            variable=self.shadow_var,
            command=self._on_toggle_filters
        ).pack(side=tk.LEFT, padx=(6, 0))

        # Ảnh nền (bàn trống) để thay tay / bóng bằng nền
        self.bg_model = BackgroundModel()
        self.tracker.bg_model = self.bg_model
        self.bg_btn = tk.Button(
            color_bar,
            text=("Học lại nền" if self.bg_model.ready
                  else "Học nền (bàn trống)"),
            command=self.learn_background
        )
        self.bg_btn.pack(side=tk.LEFT, padx=(8, 0))

        self.color_info_var = tk.StringVar(value="")
        tk.Label(
            color_bar, textvariable=self.color_info_var, anchor="w",
            fg="#666666"
        ).pack(side=tk.LEFT, padx=12, fill=tk.X, expand=True)

        # --- Khung hiển thị video + nhật ký unit bên phải ---
        body = tk.Frame(root)
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        w, h = self.DISPLAY_SIZE
        video_frame = tk.Frame(body, bg="black", width=w, height=h)
        video_frame.pack(side=tk.LEFT)
        video_frame.pack_propagate(False)

        self.video_label = tk.Label(video_frame, bg="black")
        self.video_label.pack(expand=True)

        case_frame = tk.Frame(body, padx=8)
        case_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.held_var = tk.StringVar(value="Đang theo dõi: -")
        tk.Label(
            case_frame, textvariable=self.held_var, anchor="w", fg="#1565c0",
            justify=tk.LEFT, wraplength=300
        ).pack(fill=tk.X, pady=(0, 4))

        # Mỗi Case 1 khung: số lượng + danh sách unit (mới nhất ở trên)
        self.case_lists, self.case_boxes, self.case_counts = {}, {}, {}
        for key in CASES:
            b, g, r = LINE_COLORS[key]
            box = tk.LabelFrame(
                case_frame, text=f"Case {key}: 0",
                font=("Segoe UI", 10, "bold"), fg=f"#{r:02x}{g:02x}{b:02x}",
                padx=4, pady=2
            )
            box.pack(fill=tk.BOTH, expand=True, pady=(0, 4))
            scroll = tk.Scrollbar(box)
            scroll.pack(side=tk.RIGHT, fill=tk.Y)
            lst = tk.Listbox(
                box, width=40, height=6, font=("Consolas", 9),
                yscrollcommand=scroll.set, activestyle="none"
            )
            lst.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scroll.config(command=lst.yview)
            self.case_lists[key] = lst
            self.case_boxes[key] = box
            self.case_counts[key] = 0

        btns = tk.Frame(case_frame)
        btns.pack(fill=tk.X)
        tk.Button(
            btns, text="Xoá các Case", command=self.clear_cases
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(
            btns, text="Mở cases.csv",
            command=lambda: os.path.exists(CASES_CSV) and os.startfile(CASES_CSV)
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        self.photo = None
        self.base_display = None   # frame camera mới nhất (gốc, chưa vẽ)
        self.display_scale = 1.0
        self.last_frame_id = -1

        self.fps = 0.0
        self.fps_count = 0
        self.fps_t0 = time.perf_counter()
        self.cam_fps = 0.0
        self.fps_recv0 = 0
        self.proc_ms = 0.0
        self.decode_reduce = 1     # tự chọn 2/4 khi camera độ phân giải cao
        self.source_size = (0, 0)

        # --- Các vùng (x1, y1, x2, y2) chuẩn hoá 0..1 ---
        self.zones = {
            "roi": load_roi(ROI_FILE),
            "in": load_roi(IN_ZONE_FILE),
            "out": load_roi(OUT_ZONE_FILE),
            "pkg": load_roi(PACKAGE_ZONE_FILE),
            "init": load_roi(INIT_ZONE_FILE),
        }
        for key in CASES:
            self.zones[key] = load_roi(LINE_FILES[key])
        self.draw_target = "roi"
        self.roi_drawing = False
        self.roi_drag = None       # (x0, y0, x1, y1) toạ độ trên khung hiển thị

        self.video_label.bind("<ButtonPress-1>", self._roi_press)
        self.video_label.bind("<B1-Motion>", self._roi_motion)
        self.video_label.bind("<ButtonRelease-1>", self._roi_release)
        root.bind("<Escape>", lambda e: self._end_roi_mode())

        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._update_frame()

    ZONE_FILES = {"roi": ROI_FILE, "in": IN_ZONE_FILE, "out": OUT_ZONE_FILE,
                  "pkg": PACKAGE_ZONE_FILE, "init": INIT_ZONE_FILE,
                  **LINE_FILES}
    ZONE_COLORS = {"roi": COLOR_ROI, "in": COLOR_IN_ZONE,
                   "out": COLOR_OUT_ZONE, "pkg": COLOR_PACKAGE,
                   "init": COLOR_INIT_ZONE, **LINE_COLORS}

    # ---------- Camera ----------

    def start(self):

        url = self.url_var.get().strip()
        if not url:
            return

        self.camera = IPPhoneCamera(url)
        self.camera.start()

        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.capture_btn.config(state=tk.NORMAL)
        self.url_entry.config(state=tk.DISABLED)
        self.status_var.set("Connecting...")

    def stop(self):

        if self.camera:
            # Không join để GUI không bị treo; thread daemon sẽ tự thoát
            self.camera.stop(wait=False)
            self.camera = None

        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.capture_btn.config(state=tk.DISABLED)
        self.url_entry.config(state=tk.NORMAL)
        self.status_var.set("Stopped")

        self.photo = None
        self.base_display = None
        self.last_frame_id = -1
        self.decode_reduce = 1
        self.fps_recv0 = 0
        self.video_label.config(image="")
        self._end_roi_mode()

        self.tracker.clear()
        self.detect_info_var.set("")
        self.held_var.set("Đang theo dõi: -")

    # ---------- Chụp Unit ----------

    def capture(self):

        frame = self.camera.get_frame() if self.camera else None

        if frame is None:
            messagebox.showwarning("Chụp Unit", "Chưa có hình từ camera.")
            return

        UnitCaptureDialog(self.root, frame, self._learn_unit)

    def _learn_unit(self, frame, box):
        """Học màu unit trong khung vừa vẽ, đo thử độ tách khỏi nền."""

        model = UnitModel.learn(frame, box)
        if model is None:
            messagebox.showwarning("Chụp Unit",
                                   "Khung quá nhỏ, hãy vẽ lại quanh unit.")
            return

        found, leak = model.calibrate(frame, box, self.thr_var.get())
        model.save()
        self.unit_model = model
        self.tracker.set_model(model)
        self._refresh_unit_info()

        self.detect_var.set(True)
        self.view_var.set("enhance")

        msg = f"Đã học màu Unit:\n{model.desc}\n"
        if not found:
            msg += ("\n⚠ Threshold chưa tách được unit trong ảnh chụp. "
                    "Thử hạ 'Ngưỡng' hoặc chụp lại với khung ôm sát unit.")
        if leak > 0.05:
            msg += (f"\n⚠ {leak:.0%} môi trường có màu giống unit (lọt "
                    "ngưỡng). Thử tăng 'Ngưỡng', vẽ In_Zone / Out_Zone "
                    "hoặc 'Học nền'.")
        if found and leak <= 0.05:
            msg += f"\nTách unit tốt (môi trường lọt ngưỡng {leak:.1%})."
        if self.zones["init"] is None:
            msg += ("\n\nChưa có Init_Zone: unit xuất hiện ở bất kỳ đâu "
                    "cũng được theo dõi. Bấm 'Vẽ Init_Zone' để giới hạn.")
        messagebox.showinfo("Chụp Unit", msg)

    def _refresh_unit_info(self):

        m = self.unit_model
        if m is None:
            self.unit_info_var.set(
                "Chưa có Unit: Start camera rồi bấm 'Chụp Unit' và kéo khung "
                "quanh unit.")
        else:
            self.unit_info_var.set(
                f"Màu Unit: {m.desc}  |  "
                + ("tông TỐI -> nền làm sáng" if m.dark
                   else "tông SÁNG -> nền làm tối")
                + f"  |  diện tích ~{m.area_ratio:.2%} khung")

    # ---------- Theo dõi ----------

    def _on_toggle_detect(self):

        if self.detect_var.get() and self.unit_model is None:
            self.detect_var.set(False)
            messagebox.showinfo(
                "Theo dõi Unit",
                "Chưa có Unit.\nHãy Start camera, bấm 'Chụp Unit' và kéo "
                "khung quanh unit trước."
            )
            return
        if not self.detect_var.get():
            self.tracker.clear()
            self.detect_info_var.set("")
            self.held_var.set("Đang theo dõi: -")
        self._render()

    def _on_threshold_change(self, _value):

        self.tracker.threshold = int(self.thr_var.get())

    def _on_toggle_smooth(self):

        self.tracker.smoothing = self.smooth_var.get()

    def _on_toggle_filters(self):

        self.tracker.hide_skin = self.skin_var.get()
        self.tracker.remove_shadow = self.shadow_var.get()

    def _on_toggle_roi_mask(self):

        self.tracker.clear()
        self._render()

    def learn_background(self):

        if self.camera is None or self.base_display is None:
            messagebox.showinfo("Học nền", "Hãy Start camera trước.")
            return
        if not messagebox.askokcancel(
            "Học nền",
            "Dọn trống bàn / băng tải (không vật, không tay, không bóng) "
            "rồi bấm OK.\nĐèn nên để giống lúc làm việc. Học xong trong ~1 giây."
        ):
            return
        self.bg_model.start_learning()
        self.bg_btn.config(text="Đang học nền...", state=tk.DISABLED)

    # ---------- Vòng cập nhật ----------

    def _zone_px(self, key, w, h):
        return roi_to_pixels(self.zones[key], w, h)

    def _update_frame(self):

        t_start = time.perf_counter()

        cam = self.camera

        # Chỉ giải mã + vẽ khi camera có frame mới
        if cam and cam.received_frames != self.last_frame_id:

            self.last_frame_id = cam.received_frames

            t0 = time.perf_counter()
            frame = cam.get_frame(self.decode_reduce)

            if frame is not None:

                self._choose_decode_reduce(frame)

                h, w = frame.shape[:2]
                in_px = self._zone_px("in", w, h)
                out_px = self._zone_px("out", w, h)

                # Tô đen ngoài In_Zone + trong Out_Zone (trừ lúc đang vẽ
                # vùng: cần thấy cả hình)
                if self.roi_mask_var.get() and not self.roi_drawing:
                    frame = black_out_rect(mask_outside_roi(frame, in_px),
                                           out_px)
                self.base_display = frame

                if self.bg_model.learning and self.bg_model.add(frame):
                    self.bg_btn.config(text="Học lại nền", state=tk.NORMAL)
                    self.color_info_var.set(
                        "Đã học nền: tay và bóng sẽ được thay bằng nền "
                        "trước khi threshold")

                if self.detect_var.get() and self.unit_model is not None:
                    lines = {k: self._zone_px(k, w, h) for k in CASES
                             if self.zones[k] is not None}
                    self.tracker.submit(frame, in_px, out_px,
                                        self._zone_px("init", w, h), lines)

                self._render()
                self.proc_ms = (time.perf_counter() - t0) * 1000
                self._update_fps()

        for ev in self.tracker.pop_events():
            self._on_event(ev)

        # Trừ thời gian đã xử lý để giữ đúng nhịp
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        delay = max(1, self.UPDATE_INTERVAL_MS - elapsed_ms)
        self.root.after(delay, self._update_frame)

    def _on_event(self, ev):
        """Unit biến mất sau khi đi qua line -> đưa vào Case của line đi
        qua cuối cùng (hiện lên khung Case + ghi cases.csv)."""

        case = ev.get("case")
        if ev["kind"] != "lost" or case not in self.case_lists:
            return

        w, h = ev["size"]
        k = self.decode_reduce
        cx, cy = ev["center"]
        icx, icy = ev["init_center"]
        X, Y = int(round(cx * k)), int(round(cy * k))
        t = time.strftime("%H:%M:%S", time.localtime(ev["time"]))

        lst = self.case_lists[case]
        lst.insert(0, f"{t}  {ev['id']}  ({X}, {Y})")
        if lst.size() > 500:
            lst.delete(500, tk.END)
        self.case_counts[case] += 1
        self.case_boxes[case].config(
            text=f"Case {case}: {self.case_counts[case]}")

        header = ["thoi_gian", "ma_unit", "case", "x_px", "y_px",
                  "init_x_px", "init_y_px", "cac_line_da_qua"]
        try:
            rotate_csv_if_header_changed(CASES_CSV, header)
            new_file = not os.path.exists(CASES_CSV)
            with open(CASES_CSV, "a", newline="", encoding="utf-8-sig") as f:
                wr = csv.writer(f)
                if new_file:
                    wr.writerow(header)
                wr.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S",
                                  time.localtime(ev["time"])),
                    ev["id"], case, X, Y,
                    int(round(icx * k)), int(round(icy * k)),
                    " > ".join(ev.get("crossed", [])),
                ])
        except OSError as e:
            print("Không ghi được cases.csv:", e)

    def clear_cases(self):

        for key in CASES:
            self.case_lists[key].delete(0, tk.END)
            self.case_counts[key] = 0
            self.case_boxes[key].config(text=f"Case {key}: 0")

    def _choose_decode_reduce(self, frame):
        """Camera độ phân giải cao -> giải mã ở 1/2 hoặc 1/4.
        Giữ cạnh dài >= 960 px: vẫn đủ nét cho khung 800 px."""

        if self.decode_reduce != 1:
            return

        w = max(frame.shape[:2])
        if w >= 960 * 4:
            self.decode_reduce = 4
        elif w >= 960 * 2:
            self.decode_reduce = 2

        self.source_size = (frame.shape[1], frame.shape[0])

        # Toạ độ theo frame cỡ gốc không khớp frame thu nhỏ
        if self.decode_reduce != 1:
            self.tracker.clear()

    def _update_fps(self):

        now = time.perf_counter()
        self.fps_count += 1

        if now - self.fps_t0 >= 1.0:
            dt = now - self.fps_t0
            self.fps = self.fps_count / dt
            received = self.camera.received_frames if self.camera else 0
            self.cam_fps = (received - self.fps_recv0) / dt
            self.fps_recv0 = received
            self.fps_t0 = now
            self.fps_count = 0

        w, h = self.source_size
        self.status_var.set(
            f"Camera gửi: {self.cam_fps:.1f} FPS ({w}x{h}) | "
            f"Hiển thị: {self.fps:.1f} FPS | Xử lý unit: "
            f"{self.tracker.fps:.0f} FPS"
        )

    def _render(self):
        """Thu nhỏ frame mới nhất, vẽ unit + các vùng rồi hiển thị.
        Vẽ trên ảnh đã thu nhỏ: nhanh hơn và nét vẽ không bị mảnh đi."""

        frame = self.base_display
        if frame is None:
            return

        h, w = frame.shape[:2]
        img, scale = fit_to_display(frame, *self.DISPLAY_SIZE)
        self.display_scale = scale

        tracking = self.detect_var.get() and self.unit_model is not None
        res = self.tracker.get_result() if tracking else None
        if res is not None and res["size"] != (w, h):
            res = None   # kết quả của frame cỡ khác (đổi độ phân giải)

        # Ảnh tăng cường / threshold (từ luồng xử lý, cùng tỉ lệ khung)
        view = self.view_var.get()
        if res is not None and view in ("enhance", "thresh") \
                and not self.roi_drawing:
            src = res["enhanced"] if view == "enhance" else res["mask"]
            src = cv2.resize(src, (img.shape[1], img.shape[0]),
                             interpolation=(cv2.INTER_LINEAR
                                            if view == "enhance"
                                            else cv2.INTER_NEAREST))
            img = (src if src.ndim == 3
                   else cv2.cvtColor(src, cv2.COLOR_GRAY2BGR))

        roi_px = self._zone_px("roi", w, h)

        # Viền các vùng
        if not self.roi_drag:
            for key, label in (("in", "In_Zone"), ("out", "Out_Zone"),
                               ("pkg", "Package_Zone"),
                               ("init", "Init_Zone")):
                zone_px = self._zone_px(key, w, h)
                if not zone_px:
                    continue
                color = self.ZONE_COLORS[key]
                zx1, zy1, zx2, zy2 = (int(v * scale) for v in zone_px)
                draw_dashed_rect(img, (zx1, zy1), (zx2, zy2), color, 6,
                                 2 if key == "init" else 1)
                cv2.putText(
                    img, label, (zx1 + 4, zy2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
                )
            # Line A / B / C
            for key in CASES:
                ln = self._zone_px(key, w, h)
                if not ln:
                    continue
                p1 = (int(ln[0] * scale), int(ln[1] * scale))
                p2 = (int(ln[2] * scale), int(ln[3] * scale))
                color = LINE_COLORS[key]
                cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
                cv2.circle(img, p1, 4, color, -1)
                cv2.circle(img, p2, 4, color, -1)
                draw_label(img, p2[0] + 4, p2[1], f"Line {key}", color)
            if roi_px:
                rx1, ry1, rx2, ry2 = (int(v * scale) for v in roi_px)
                cv2.rectangle(img, (rx1, ry1), (rx2, ry2), COLOR_ROI, 2)
                cv2.putText(
                    img, "ROI", (rx1 + 4, ry1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ROI, 2
                )

        # Unit đang theo dõi
        if res is not None:
            lines = draw_units(img, res, scale, self.decode_reduce,
                               self._zone_px("pkg", w, h), roi_px,
                               self.show_blob_var.get())
            n_blob = len(res["blobs"])
            if not self.roi_drawing:
                self.detect_info_var.set(
                    f"Theo dõi {len(lines)} unit | {n_blob} mảng tách được | "
                    f"xử lý {res['ms']:.0f} ms"
                    + ("" if self.zones["init"] else
                       " | chưa có Init_Zone: theo dõi unit ở mọi nơi"))
            self.held_var.set("Đang theo dõi:\n" + ("\n".join(lines) or "-"))
        elif tracking and not self.roi_drawing:
            self.detect_info_var.set("Đang xử lý...")

        # Khung vùng đang kéo (đã theo toạ độ hiển thị)
        if self.roi_drag and self.draw_target in CASES:
            x0, y0, x1, y1 = self.roi_drag
            cv2.line(img, (x0, y0), (x1, y1),
                     LINE_COLORS[self.draw_target], 2, cv2.LINE_AA)
        elif self.roi_drag:
            x0, y0, x1, y1 = self.roi_drag
            cv2.rectangle(
                img,
                (min(x0, x1), min(y0, y1)),
                (max(x0, x1), max(y0, y1)),
                self.ZONE_COLORS.get(self.draw_target, (0, 255, 255)),
                2
            )

        photo = to_photo(img)
        if photo is None:
            return

        self.photo = photo
        self.video_label.config(image=self.photo)

    # ---------- Vẽ vùng ----------

    def begin_roi(self, target="roi"):
        """target: "roi" / "in" / "out" / "pkg" / "init"."""

        name = self.ZONE_NAMES[target]
        if self.base_display is None:
            messagebox.showinfo(name, f"Hãy Start camera trước khi vẽ {name}.")
            return

        self._end_roi_mode()
        self.draw_target = target
        self.roi_drawing = True
        self.video_label.config(cursor="crosshair")
        self.zone_btns[target].config(relief=tk.SUNKEN, bg="#ffeb3b")
        self.detect_info_var.set(
            f"Kéo chuột trên hình để vẽ {name} (Esc để huỷ)"
        )

    def _end_roi_mode(self):

        self.roi_drawing = False
        self.roi_drag = None
        self.video_label.config(cursor="")
        for btn in self.zone_btns.values():
            btn.config(relief=tk.RAISED, bg="SystemButtonFace")

    def _clamp_display(self, x, y):

        if self.photo is None:
            return x, y
        return (
            min(max(x, 0), self.photo.width() - 1),
            min(max(y, 0), self.photo.height() - 1)
        )

    def _roi_press(self, event):

        if not self.roi_drawing:
            return
        x, y = self._clamp_display(event.x, event.y)
        self.roi_drag = (x, y, x, y)

    def _roi_motion(self, event):

        if not (self.roi_drawing and self.roi_drag):
            return
        x, y = self._clamp_display(event.x, event.y)
        self.roi_drag = (*self.roi_drag[:2], x, y)
        self._render()

    def _roi_release(self, event):

        if not (self.roi_drawing and self.roi_drag):
            return

        x0, y0, _, _ = self.roi_drag
        x1, y1 = self._clamp_display(event.x, event.y)
        target = self.draw_target
        self._end_roi_mode()

        pw, ph = self.photo.width(), self.photo.height()
        if target in CASES:
            # Line: giữ đúng 2 đầu mút theo thứ tự kéo
            if ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 < 10:
                self._render()
                return
            self.set_zone(target, (x0 / pw, y0 / ph, x1 / pw, y1 / ph))
            return

        if abs(x1 - x0) < 10 or abs(y1 - y0) < 10:
            self._render()
            return

        # Đổi sang toạ độ chuẩn hoá (không phụ thuộc độ phân giải)
        rect = (
            min(x0, x1) / pw, min(y0, y1) / ph,
            max(x0, x1) / pw, max(y0, y1) / ph,
        )
        self.set_zone(target, rect)

    def set_zone(self, which, rect):
        """which: "roi" / "in" / "out" / "pkg" / "init" / "A" / "B" / "C".
        rect None = xoá."""

        self._end_roi_mode()
        self.zones[which] = rect
        save_roi(rect, self.ZONE_FILES[which])
        if which in ("in", "out", "init"):
            self.tracker.clear()   # vùng xét đổi -> theo dõi lại từ đầu
        self.detect_info_var.set("")
        self._render()

    def on_close(self):

        self.stop()
        self.tracker.stop()
        self.root.destroy()


def main():

    root = tk.Tk()
    CameraApp(root, "http://192.168.1.251:8080/video")
    root.mainloop()


if __name__ == "__main__":
    main()
