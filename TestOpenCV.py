
import csv
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import requests
import threading
import time
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model gốc (COCO) chỉ dùng làm điểm khởi đầu khi train
BASE_MODEL = os.path.join(BASE_DIR, "yolov8n.pt")

# Model đã train - chỉ nhận diện các vật thể bạn đã chụp mẫu
CUSTOM_MODEL = os.path.join(BASE_DIR, "custom_model.pt")

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

# Cấu hình tracker (ByteTrack) - tạo tự động lần đầu, có thể sửa tay
TRACKER_CFG = os.path.join(BASE_DIR, "tracker.yaml")

TRACKER_DEFAULT = """\
# ByteTrack - giữ ID vật thể giữa các frame
tracker_type: bytetrack
track_high_thresh: 0.25   # ngưỡng ghép khung lần 1
track_low_thresh: 0.1     # ngưỡng ghép khung lần 2 (khung độ tin cậy thấp)
new_track_thresh: 0.25    # ngưỡng tạo ID mới
# Số frame giữ ID khi vật thể bị che / mất nhận diện tạm thời.
# Nhận diện ~25 frame/giây -> 90 frame ~ 3-4 giây.
track_buffer: 90
match_thresh: 0.8
fuse_score: True
"""


def write_tracker_config():

    if not os.path.exists(TRACKER_CFG):
        with open(TRACKER_CFG, "w", encoding="utf-8") as f:
            f.write(TRACKER_DEFAULT)


# Vùng ROI lưu lại giữa các lần mở chương trình
ROI_FILE = os.path.join(BASE_DIR, "roi.json")

# 3 vùng (đều là hình chữ nhật, lưu toạ độ chuẩn hoá 0..1):
#   ROI      : chỉ để đếm / ghi vật TRONG hay NGOÀI ROI.
#   In_Zone  : vùng làm việc. NGOÀI vùng này tô đen, và CHỈ nhận diện vật có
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
COLOR_PICKED = (0, 200, 255)   # vàng cam - chỗ vật vừa bị gắp lên

COLOR_TRAIL = (255, 0, 255)    # tím - đường đi của vật bị gắp
COLOR_GRIPPER = (180, 120, 60) # xanh xám - tay gắp

# Nhật ký gắp / thả
EVENTS_CSV = os.path.join(BASE_DIR, "events.csv")

# Tên lớp được coi là TAY GẮP (không phải vật). Chụp mẫu tay gắp với một
# trong các tên này rồi train -> khi vật bị che hết vẫn biết vật đi đâu.
GRIPPER_NAMES = {"tay_gap", "tay gap", "gripper"}


def is_gripper(name):
    return name.strip().lower() in GRIPPER_NAMES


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


THRESH_MIN_AREA = 0.0005   # ảnh threshold: bỏ mảng < 0.05% khung hình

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


def threshold_view(img, models, roi_px, hide_skin=False, bg=None,
                   remove_shadow=True):
    """Ảnh nhị phân (BGR) để xem threshold: trắng = điểm lọt ngưỡng.
    models: các ColorModel đã học (dùng được) -> threshold HSV theo màu vật.
    Chưa học màu -> Otsu trên ảnh xám (tính ngưỡng chỉ trong ROI).
    roi_px: vùng xét theo toạ độ của img (hoặc None).
    hide_skin / remove_shadow: tay, bóng -> thay bằng ảnh nền bg (cùng cỡ
    img) trước khi threshold. Trả về (ảnh, mô tả)."""

    h, w = img.shape[:2]
    img = clean_image(img, bg, hide_skin, remove_shadow)
    if roi_px is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in roi_px)
        x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    if models:
        # Lọc nhiễu hạt JPEG trước khi so ngưỡng
        hsv = cv2.cvtColor(cv2.medianBlur(img, 5), cv2.COLOR_BGR2HSV)
        m = np.zeros((h, w), np.uint8)
        for model in models:
            m = cv2.bitwise_or(m, model.mask(hsv))
        desc = f"HSV mau da hoc ({len(models)} nguong)"
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t, _ = cv2.threshold(gray[y1:y2, x1:x2], 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, m = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
        desc = f"Otsu {int(t)} (chua hoc mau)"

    # Bỏ đốm lẻ: open xoá chấm, close lấp lỗ, rồi bỏ mảng quá nhỏ
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < THRESH_MIN_AREA * h * w)[0]
    small = small[small > 0]
    if len(small):
        m[np.isin(lab, small)] = 0

    if bg is None:
        desc += " | CHUA HOC NEN" if (hide_skin or remove_shadow) else ""
    else:
        desc += ((" | tay->nen" if hide_skin else "")
                 + (" | bo bong" if remove_shadow else ""))

    out_mask = np.zeros_like(m)
    out_mask[y1:y2, x1:x2] = m[y1:y2, x1:x2]
    return cv2.cvtColor(out_mask, cv2.COLOR_GRAY2BGR), desc


def box_iou(a, b):
    """Tỉ lệ diện tích chồng nhau của 2 khung (0..1)."""

    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


# Khung mới chồng > 30% lên vật đã có = khung trùng của cùng 1 vật
DUPLICATE_IOU = 0.3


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


def frame_to_photo(frame, max_w, max_h):
    """Trả về (photo, scale)."""

    img, scale = fit_to_display(frame, max_w, max_h)
    return to_photo(img), scale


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


def draw_trips(img, trips, grippers, scale):
    """Vẽ vật bị gắp đi đâu:
    - khung nét đứt vàng cam: chỗ vật nằm trước khi bị gắp
    - mũi tên tím: hướng đang đi (không vẽ đường đi)
    - khung nét đứt tím: vị trí ước tính khi vật bị che hết (theo tay gắp)"""

    for g in grippers:
        x1, y1, x2, y2 = (int(v * scale) for v in g)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_GRIPPER, 2)
        draw_label(img, x1, y1, "tay gap", COLOR_GRIPPER)

    for t in trips:

        active = t["state"] in (PickTracker.MOVING, PickTracker.PICKED)

        # Chỗ cũ (chỉ khi đang gắp)
        if active and t["from_box"]:
            x1, y1, x2, y2 = (int(v * scale) for v in t["from_box"])
            draw_dashed_rect(img, (x1, y1), (x2, y2), COLOR_PICKED)
            draw_label(img, x1, y1, f"{t['obj_id']} cho cu", COLOR_PICKED,
                       (0, 0, 0))

        # Đường đi không vẽ nữa; chỉ dùng điểm cuối để đặt mũi tên / nhãn
        pts = np.array(
            [(int(x * scale), int(y * scale)) for x, y in t["path"][-1:]],
            np.int32
        )

        # Hướng đang đi
        if t["heading"] and len(pts):
            dx, dy = t["heading"]
            n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            tip = (int(pts[-1][0] + dx / n * 45), int(pts[-1][1] + dy / n * 45))
            cv2.arrowedLine(img, tuple(pts[-1]), tip, COLOR_TRAIL, 3,
                            cv2.LINE_AA, tipLength=0.4)

        # YOLO không thấy: vị trí tìm bằng threshold màu / theo tay gắp
        if t["est_box"]:
            x1, y1, x2, y2 = (int(v * scale) for v in t["est_box"])
            draw_dashed_rect(img, (x1, y1), (x2, y2), COLOR_TRAIL)
            draw_label(img, x1, y1, f"{t['obj_id']} theo {t['src']}",
                       COLOR_TRAIL)
        elif t["state"] == PickTracker.PICKED:
            if len(pts):
                draw_label(img, int(pts[-1][0]), int(pts[-1][1]),
                           f"{t['obj_id']} DANG GAP - khong thay", COLOR_PICKED,
                           (0, 0, 0))


def draw_masks(img, masks, scale):
    """Tô tím các điểm ảnh lọt threshold màu (để kiểm tra ngưỡng)."""

    ih, iw = img.shape[:2]
    for x0, y0, m in masks:
        sx, sy = int(x0 * scale), int(y0 * scale)
        mw, mh = int(m.shape[1] * scale), int(m.shape[0] * scale)
        if mw < 1 or mh < 1:
            continue
        ms = cv2.resize(m, (mw, mh), interpolation=cv2.INTER_NEAREST)
        ms = ms[:max(0, ih - sy), :max(0, iw - sx)]
        roi = img[sy:sy + ms.shape[0], sx:sx + ms.shape[1]]
        sel = ms > 0
        roi[sel] = (roi[sel] * 0.4 + np.array(COLOR_TRAIL) * 0.6).astype(np.uint8)
        cv2.rectangle(img, (sx, sy), (sx + ms.shape[1], sy + ms.shape[0]),
                      COLOR_TRAIL, 1)


def draw_detections(img, dets, roi_px, scale, pkg_px=None):
    """Vẽ khung lên ảnh hiển thị (đã thu nhỏ theo scale).
    Trong Package_Zone = xanh dương (ưu tiên), trong ROI = xanh lá,
    ngoài ROI = đỏ. roi_px, pkg_px theo toạ độ frame gốc.
    Trả về ({tên: [số trong ROI, số ngoài ROI]}, [mã trong], [mã ngoài],
    [mã trong Package_Zone])."""

    counts = {}
    ids_in, ids_out, ids_pkg = [], [], []

    for name, conf, box, obj_id, state in dets:

        inside = roi_px is None or box_in_roi(box, roi_px)
        in_pkg = pkg_px is not None and box_in_roi(box, pkg_px)
        color = (COLOR_PACKAGE if in_pkg
                 else COLOR_IN_ROI if inside else COLOR_OUT_ROI)

        c = counts.setdefault(name, [0, 0])
        c[0 if inside else 1] += 1

        if obj_id:
            (ids_in if inside else ids_out).append(obj_id)
            if in_pkg:
                ids_pkg.append(obj_id)

        x1, y1, x2, y2 = (int(v * scale) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        label = (f"{obj_id or '?'} {name} "
                 + ("THR" if conf < 0 else f"{conf:.2f}"))
        if in_pkg:
            label += " PKG"
        if state == PickTracker.MOVING:
            label += " - DANG GAP"   # cv2 không vẽ được dấu tiếng Việt
        draw_label(img, x1, y1, label, color)

    return counts, sorted(ids_in), sorted(ids_out), sorted(ids_pkg)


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



class ColorModel:
    """Ngưỡng màu HSV của 1 vật, học từ khung YOLO lúc vật nằm yên, thấy rõ.
    Dùng để tìm vật bằng threshold khi YOLO không nhận ra (bị kẹp, bị nhấc
    lên, nghiêng...) -> vẫn biết vật ở đâu theo thời gian thực."""

    INNER = 0.6         # chỉ lấy 60% giữa khung (tránh lẫn nền ở viền)
    HUE_MARGIN = 6      # nới dải Hue thêm +-6
    LOW_SAT = 45        # vật có độ bão hoà thấp (xám/trắng/đen)
    BG_MAX = 0.15       # > 15% vùng nền quanh vật lọt ngưỡng = màu giống nền
    BG_MAX_FRAME = 0.10  # > 10% phần còn lại của khung hình lọt ngưỡng = vô dụng
    COLOR_FRAC = 0.25   # >= 25% điểm ảnh có màu (S cao) -> học theo các màu
    PEAK_MIN = 0.08     # cụm Hue chiếm >= 8% điểm có màu mới lấy
    MAX_PEAKS = 4       # tối đa 4 cụm màu (vật nhiều sọc màu)
    PEAK_WIDTH = 30     # 1 cụm Hue rộng tối đa 30 (thang 0..179)
    MIN_PART = 0.08     # tìm thấy >= 8% diện tích vật mới tính (vật bị che)
    MAX_PART = 2.0      # mảng màu > 2 lần diện tích vật = nền, bỏ
    MAX_SIZE = 1.8      # mảng màu rộng / cao > 1.8 lần vật = nền, bỏ

    def __init__(self, ranges, area, bg_ratio, desc):
        self.ranges = ranges        # list (lo, hi) cho cv2.inRange
        self.area = area            # diện tích vật lúc học (pixel)
        self.bg_ratio = bg_ratio    # tỉ lệ nền lọt ngưỡng
        self.desc = desc            # mô tả ngưỡng để hiển thị
        # Vị trí phần MÀU trong khung vật (x1, y1, x2, y2 chuẩn hoá 0..1 theo
        # khung vật lúc học). Phần xám/kim loại của vật không lọt threshold,
        # nên khung threshold nhỏ hơn vật -> dùng cái này để suy ra khung vật.
        self.part = None
        self.groups = [list(range(len(ranges)))]   # cụm màu -> chỉ số dải

    @property
    def reliable(self):
        return self.bg_ratio <= self.BG_MAX

    def mask(self, hsv):
        m = None
        for lo, hi in self.ranges:
            r = cv2.inRange(hsv, lo, hi)
            m = r if m is None else cv2.bitwise_or(m, r)
        return m

    @classmethod
    def _hue_peaks(cls, hues):
        """Các dải Hue hẹp quanh những màu chính. Trả về list CỤM, mỗi cụm
        là list (lo, hi) (dải vắt qua 0 được tách làm 2 trong cùng cụm)."""

        hist = np.bincount(hues.astype(int) % 180, minlength=180).astype(float)
        # Làm mịn vòng tròn (Hue 179 sát 0)
        hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]],
                           np.ones(7) / 7, mode="valid")
        total = hist.sum()
        ranges = []
        for _ in range(cls.MAX_PEAKS):
            peak = int(hist.argmax())
            if hist[peak] <= 0:
                break
            lo = hi = peak
            # Nở sang 2 bên khi còn >= 15% đỉnh
            while (hi - lo < cls.PEAK_WIDTH
                   and hist[(lo - 1) % 180] >= 0.15 * hist[peak]):
                lo -= 1
            while (hi - lo < cls.PEAK_WIDTH
                   and hist[(hi + 1) % 180] >= 0.15 * hist[peak]):
                hi += 1
            idx = [k % 180 for k in range(lo, hi + 1)]
            mass = hist[idx].sum()
            hist[idx] = 0
            if mass < cls.PEAK_MIN * total:
                continue
            lo, hi = lo - cls.HUE_MARGIN, hi + cls.HUE_MARGIN
            if lo < 0:
                ranges.append([(lo + 180, 179), (0, hi)])
            elif hi > 179:
                ranges.append([(lo, 179), (0, hi - 180)])
            else:
                ranges.append([(lo, hi)])
        return ranges or [[(0, 179)]]

    @classmethod
    def learn(cls, frame, box):
        """Học ngưỡng HSV từ phần giữa khung vật. Trả về ColorModel/None."""

        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 10 or bh < 10:
            return None

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix1, ix2 = int(cx - bw * cls.INNER / 2), int(cx + bw * cls.INNER / 2)
        iy1, iy2 = int(cy - bh * cls.INNER / 2), int(cy + bh * cls.INNER / 2)
        hsv = cv2.cvtColor(frame[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
        H, S, V = (hsv[..., i].ravel().astype(np.float32) for i in range(3))

        colored = (S >= cls.LOW_SAT) & (V >= 40)

        if colored.mean() < cls.COLOR_FRAC:
            # Vật xám/trắng/đen: Hue vô nghĩa -> chỉ dùng S, V
            h_groups = [[(0, 179)]]
            s_lo = 0
            s_hi = min(255, np.percentile(S, 95) + 40)
            v_lo = max(0, np.percentile(V, 5) * 0.7)
            v_hi = min(255, np.percentile(V, 95) * 1.3 + 10)
            kind = "xám"
        else:
            # Vật có màu (có thể nhiều sọc màu): chỉ học từ điểm có màu, tách
            # thành vài cụm Hue hẹp. Không gộp thành 1 dải rộng, vì dải rộng
            # + S từ 0 sẽ lọt cả sàn xám / khung inox -> trắng khắp ảnh.
            h_groups = cls._hue_peaks(H[colored])
            Sc, Vc = S[colored], V[colored]
            # S dưới >= LOW_SAT: loại sàn xám, inox, giấy trắng
            s_lo = max(cls.LOW_SAT, np.percentile(Sc, 5) * 0.7)
            s_hi = 255
            # Nhấc lên thường tối hơn (bóng tay gắp) -> nới ngưỡng V dưới,
            # nhưng không xuống quá 40 (tránh nền đen / băng tải lọt ngưỡng)
            v_lo = max(40, np.percentile(Vc, 5) * 0.5)
            v_hi = 255
            kind = f"{len(h_groups)} cụm màu"

        h_ranges = [r for g in h_groups for r in g]
        ranges = [
            (np.array([hl, s_lo, v_lo], np.uint8),
             np.array([hh, s_hi, v_hi], np.uint8))
            for hl, hh in h_ranges
        ]
        desc = (" | ".join(f"H {hl}-{hh}" for hl, hh in h_ranges)
                + f", S {int(s_lo)}-{int(s_hi)}, V {int(v_lo)}-{int(v_hi)}")

        model = cls(ranges, bw * bh, 0.0, desc)
        # Chỉ số các dải thuộc từng cụm màu
        k = 0
        model.groups = []
        for g in h_groups:
            model.groups.append(list(range(k, k + len(g))))
            k += len(g)

        # Kiểm tra nền quanh vật: nền lọt ngưỡng nhiều thì threshold vô dụng
        rx1, ry1 = max(0, x1 - bw // 2), max(0, y1 - bh // 2)
        rx2, ry2 = min(fw, x2 + bw // 2), min(fh, y2 + bh // 2)
        ring = model.mask(cv2.cvtColor(frame[ry1:ry2, rx1:rx2],
                                       cv2.COLOR_BGR2HSV))
        ring[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] = 0
        ring_px = (rx2 - rx1) * (ry2 - ry1) - bw * bh
        ring_ratio = (cv2.countNonZero(ring) / ring_px) if ring_px > 0 else 1.0

        # Kiểm tra thêm CẢ khung hình (thu nhỏ cho nhanh), trừ khung vật:
        # vòng nền sát vật có thể là băng tải đen, còn sàn ở xa lại lọt ngưỡng
        f = min(1.0, 320 / max(fw, fh))
        small = cv2.resize(frame, None, fx=f, fy=f,
                           interpolation=cv2.INTER_AREA)
        fm = model.mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        fm[int(y1 * f):int(y2 * f) + 1, int(x1 * f):int(x2 * f) + 1] = 0
        rest = fm.size - (int(y2 * f) - int(y1 * f) + 1) * (int(x2 * f) - int(x1 * f) + 1)
        frame_ratio = cv2.countNonZero(fm) / max(rest, 1)

        # Quy về thang BG_MAX: khung hình lọt quá BG_MAX_FRAME = không tin cậy
        model.bg_ratio = max(ring_ratio,
                             frame_ratio * cls.BG_MAX / cls.BG_MAX_FRAME)
        model.desc += (f" ({kind}, nền gần lọt {ring_ratio:.0%},"
                       f" cả hình lọt {frame_ratio:.0%})")

        # Ghi nhớ phần màu nằm ở đâu trong khung vật
        r = model.refine(frame, (x1, y1, x2, y2), full=False)
        if r is not None:
            model.part = ((r[0] - x1) / bw, (r[1] - y1) / bh,
                          (r[2] - x1) / bw, (r[3] - y1) / bh)
        return model

    GROUP_MIN = 0.05         # cụm màu chiếm >= 5% điểm lọt ngưỡng = có mặt

    def group_masks(self, hsv):
        """Mask riêng cho từng cụm màu."""
        out = []
        for idx in self.groups:
            g = None
            for i in idx:
                r = cv2.inRange(hsv, *self.ranges[i])
                g = r if g is None else cv2.bitwise_or(g, r)
            out.append(g)
        return out

    def colors_match(self, gms, m, cx, cy, w, h):
        """Vùng (w x h) quanh (cx, cy) có đủ các cụm màu của vật không.
        Vật >= 2 cụm màu -> cần >= 2 cụm có mặt (nền cùng 1 màu như thanh
        inox ánh cam sẽ không qua)."""
        if len(self.groups) < 2:
            return True
        H, W = m.shape[:2]
        x1, y1 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
        x2, y2 = min(W, int(cx + w / 2)), min(H, int(cy + h / 2))
        sel = m[y1:y2, x1:x2] > 0
        total = sel.sum()
        if total == 0:
            return False
        present = sum(
            1 for g in gms
            if (g[y1:y2, x1:x2][sel] > 0).sum() >= self.GROUP_MIN * total
        )
        return present >= 2

    REFINE_PAD = 0.15        # threshold trong khung YOLO nới thêm 15% mỗi bên
    REFINE_MIN = 0.15        # lọt ngưỡng >= 15% diện tích lúc học mới dùng
    REFINE_MIN_IOU = 0.3     # khung threshold phải chồng >= 30% khung YOLO

    def refine(self, frame, box, others=(), hide_skin=False, bg=None,
               remove_shadow=True, full=True):
        """YOLO đã thấy vật ở `box` -> threshold trong khung (nới REFINE_PAD)
        để lấy toạ độ chính xác: khung bao các điểm lọt ngưỡng (gộp mọi mảng
        màu của vật, kể cả vật nhiều sọc màu). others: khung vật khác.
        full: suy ra khung CẢ vật từ khung phần màu (theo self.part).
        Trả về (x1, y1, x2, y2) hoặc None nếu threshold không đủ tin."""

        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * self.REFINE_PAD, (y2 - y1) * self.REFINE_PAD
        wx1, wy1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        wx2, wy2 = int(min(fw, x2 + px)), int(min(fh, y2 + py))
        if wx2 - wx1 < 6 or wy2 - wy1 < 6:
            return None

        crop = frame[wy1:wy2, wx1:wx2]
        bg_crop = None if bg is None else bg[wy1:wy2, wx1:wx2]
        crop = clean_image(crop, bg_crop, hide_skin, remove_shadow)
        m = self.mask(cv2.cvtColor(cv2.medianBlur(crop, 3),
                                   cv2.COLOR_BGR2HSV))

        # Phần của vật khác (ngoài khung vật này) -> bỏ
        own = np.zeros_like(m)
        own[int(y1 - wy1):int(y2 - wy1), int(x1 - wx1):int(x2 - wx1)] = 1
        for ob in others:
            ox1, oy1 = max(0, int(ob[0] - wx1)), max(0, int(ob[1] - wy1))
            ox2, oy2 = int(ob[2] - wx1), int(ob[3] - wy1)
            if ox2 > 0 and oy2 > 0:
                region = m[oy1:max(oy1, oy2), ox1:max(ox1, ox2)]
                region[own[oy1:max(oy1, oy2), ox1:max(ox1, ox2)] == 0] = 0

        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        # Bỏ mảng nhỏ (< 2% diện tích vật) để khung không bị kéo bởi nhiễu
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        keep = [i for i in range(1, n)
                if stats[i, cv2.CC_STAT_AREA] >= 0.02 * self.area]
        if not keep:
            return None
        sel = np.isin(lab, keep)
        if sel.sum() < self.REFINE_MIN * self.area:
            return None

        ys, xs = np.nonzero(sel)
        cx1, cy1 = wx1 + xs.min(), wy1 + ys.min()
        cx2, cy2 = wx1 + xs.max() + 1, wy1 + ys.max() + 1
        part = self.part
        if full and part and part[2] - part[0] > 0.1 and part[3] - part[1] > 0.1:
            # Khung phần màu -> khung cả vật
            ow = (cx2 - cx1) / (part[2] - part[0])
            oh = (cy2 - cy1) / (part[3] - part[1])
            ox, oy = cx1 - part[0] * ow, cy1 - part[1] * oh
            out = (int(round(ox)), int(round(oy)),
                   int(round(ox + ow)), int(round(oy + oh)))
        else:
            out = (int(cx1), int(cy1), int(cx2), int(cy2))
        if box_iou(out, box) < self.REFINE_MIN_IOU:
            return None
        return out

    def locate(self, frame, center, size, extra, exclude, hide_skin=False,
               bg=None, remove_shadow=True):
        """Tìm vật bằng threshold trong cửa sổ quanh `center`.
        size: (rộng, cao) vật; extra: nới thêm cửa sổ (px); exclude: các khung
        của vật khác (bỏ qua). Trả về (box, center, (x0, y0, mask)) hoặc None."""

        fh, fw = frame.shape[:2]
        bw, bh = size
        hw, hh = bw * 1.5 + extra, bh * 1.5 + extra
        wx1, wy1 = int(max(0, center[0] - hw)), int(max(0, center[1] - hh))
        wx2, wy2 = int(min(fw, center[0] + hw)), int(min(fh, center[1] + hh))
        if wx2 - wx1 < 4 or wy2 - wy1 < 4:
            return None

        crop = frame[wy1:wy2, wx1:wx2]
        bg_crop = None if bg is None else bg[wy1:wy2, wx1:wx2]
        # Cửa sổ lớn (mất dấu lâu) -> xử lý ở 1/2 độ phân giải cho nhẹ
        f = 0.5 if crop.shape[0] * crop.shape[1] > 250_000 else 1.0
        if f != 1.0:
            crop = cv2.resize(crop, None, fx=f, fy=f,
                              interpolation=cv2.INTER_AREA)
            if bg_crop is not None:
                bg_crop = cv2.resize(bg_crop, (crop.shape[1], crop.shape[0]),
                                     interpolation=cv2.INTER_AREA)

        # Tay + bóng -> thay bằng nền: không bám nhầm vào tay / bóng
        crop = clean_image(crop, bg_crop, hide_skin, remove_shadow)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        m = self.mask(hsv)

        for ex in exclude:   # vật khác cùng màu -> không bám nhầm
            ex1 = max(0, int((ex[0] - wx1) * f))
            ey1 = max(0, int((ex[1] - wy1) * f))
            ex2, ey2 = int((ex[2] - wx1) * f), int((ex[3] - wy1) * f)
            if ex2 > 0 and ey2 > 0:
                m[ey1:max(ey1, ey2), ex1:max(ex1, ex2)] = 0

        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        n, _, stats, cents = cv2.connectedComponentsWithStats(m)
        gms = self.group_masks(hsv) if len(self.groups) >= 2 else None
        box_diag = (bw * bw + bh * bh) ** 0.5
        area_scale = 1 / (f * f)
        best = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] * area_scale
            if not (self.MIN_PART * self.area <= area <= self.MAX_PART * self.area):
                continue
            if (stats[i, cv2.CC_STAT_WIDTH] / f > self.MAX_SIZE * max(bw, bh)
                    or stats[i, cv2.CC_STAT_HEIGHT] / f > self.MAX_SIZE * max(bw, bh)):
                continue   # dài / to hơn vật nhiều = nền (thanh inox...)
            if gms is not None and not self.colors_match(
                    gms, m, cents[i][0], cents[i][1], bw * f * 1.2,
                    bh * f * 1.2):
                continue   # thiếu các màu khác của vật = không phải vật
            c = (cents[i][0] / f + wx1, cents[i][1] / f + wy1)
            d = ((c[0] - center[0]) ** 2 + (c[1] - center[1]) ** 2) ** 0.5
            score = area / (1 + (d / box_diag) ** 2)   # to và gần thì tốt
            if best is None or score > best[0]:
                x, y, w_, h_ = (v / f for v in stats[i, :4])
                best = (score, (int(wx1 + x), int(wy1 + y),
                                int(wx1 + x + w_), int(wy1 + y + h_)), c)

        if best is None:
            return None
        if f != 1.0:   # mask để hiển thị: trả về đúng kích thước cửa sổ
            m = cv2.resize(m, (wx2 - wx1, wy2 - wy1),
                           interpolation=cv2.INTER_NEAREST)
        return best[1], best[2], (wx1, wy1, m)


class BoxSmoother:
    """Làm mướt toạ độ khung của từng vật (theo obj_id).

    1) Kalman filter mô hình vận tốc không đổi cho TÂM khung
       (trạng thái cx, cy, vx, vy), tính theo thời gian thực giữa 2 lần
       đo nên không phụ thuộc FPS nhận diện -> bớt rung, bám kịp khi vật
       di chuyển đều.
    2) EMA trên tâm sau Kalman (lọc nốt rung nhỏ) và trên RỘNG / CAO khung
       (YOLO hay co giãn khung dù vật đứng yên).
    Hệ số EMA tính theo thời gian: alpha = 1 - exp(-dt / tau).

    Vật nhảy quá xa (khác vật / nhận lại mã) hoặc mất quá lâu -> khởi tạo
    lại từ vị trí đo, không kéo lê vệt cũ. Các ngưỡng tính theo tỉ lệ
    đường chéo khung hình nên không phụ thuộc độ phân giải.
    """

    ACCEL = 1.5          # nhiễu quá trình: gia tốc ~1.5 đường chéo/s²
    MEAS = 0.005         # nhiễu đo: ~0.5% đường chéo
    TAU_POS = 0.05       # EMA tâm (giây) - nhỏ = bám nhanh
    TAU_SIZE = 0.15      # EMA rộng/cao (giây) - lớn = mướt hơn
    JUMP_RATIO = 0.15    # lệch dự đoán > 15% đường chéo = khởi tạo lại
    RESET_S = 0.7        # mất đo > 0.7s = khởi tạo lại
    FORGET_S = 5.0       # bỏ bộ lọc của vật mất > 5s

    def __init__(self):
        self.tracks = {}   # obj_id -> dict(x, P, t, pos, size)

    def reset(self):
        self.tracks.clear()

    def _init(self, oid, c, size, now, diag):
        P = np.diag([1.0, 1.0, 25.0, 25.0]) * (self.MEAS * diag) ** 2
        self.tracks[oid] = {
            "x": np.array([c[0], c[1], 0.0, 0.0]), "P": P, "t": now,
            "pos": c, "size": size,
        }

    def update(self, oid, box, now, diag):
        """box (x1, y1, x2, y2) đo được -> box đã làm mướt (int)."""

        c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        size = (box[2] - box[0], box[3] - box[1])
        tr = self.tracks.get(oid)
        dt = now - tr["t"] if tr else 0.0

        if tr is None or dt > self.RESET_S:
            self._init(oid, c, size, now, diag)
            return tuple(int(round(v)) for v in box)
        if dt <= 0:
            dt = 1e-3

        # --- Kalman: dự đoán ---
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                      [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        q = (self.ACCEL * diag) ** 2
        q11, q12, q22 = dt ** 4 / 4 * q, dt ** 3 / 2 * q, dt ** 2 * q
        Q = np.array([[q11, 0, q12, 0], [0, q11, 0, q12],
                      [q12, 0, q22, 0], [0, q12, 0, q22]])
        x = F @ tr["x"]
        P = F @ tr["P"] @ F.T + Q

        z = np.array(c)
        y = z - x[:2]                       # sai lệch đo - dự đoán
        if np.hypot(*y) > self.JUMP_RATIO * diag:
            self._init(oid, c, size, now, diag)
            return tuple(int(round(v)) for v in box)

        # --- Kalman: hiệu chỉnh (H = [I 0]) ---
        R = np.eye(2) * (self.MEAS * diag) ** 2
        S = P[:2, :2] + R
        K = P[:, :2] @ np.linalg.inv(S)
        x = x + K @ y
        P = P - K @ P[:2, :]

        # --- EMA ---
        a_pos = 1 - np.exp(-dt / self.TAU_POS)
        a_size = 1 - np.exp(-dt / self.TAU_SIZE)
        # Dời vị trí EMA cũ theo vận tốc Kalman rồi mới trộn -> vật đi đều
        # không bị trễ, chỉ lọc phần rung.
        px, py = tr["pos"][0] + x[2] * dt, tr["pos"][1] + x[3] * dt
        pos = (px + a_pos * (x[0] - px), py + a_pos * (x[1] - py))
        sw, sh = tr["size"]
        size = (sw + a_size * (size[0] - sw), sh + a_size * (size[1] - sh))

        tr.update(x=x, P=P, t=now, pos=pos, size=size)
        hw, hh = size[0] / 2, size[1] / 2
        return (int(round(pos[0] - hw)), int(round(pos[1] - hh)),
                int(round(pos[0] + hw)), int(round(pos[1] + hh)))

    def prune(self, now):
        for oid in [k for k, t in self.tracks.items()
                    if now - t["t"] > self.FORGET_S]:
            del self.tracks[oid]


class PickTracker:
    """Xác định vật bị GẮP LÊN / THẢ XUỐNG và vật bị gắp ĐI ĐÂU.

    Gắp lên (từ trạng thái nằm yên) khi:
      - vật MẤT nhận diện >= PICK_CONFIRM_S giây (bị kẹp che gần hết), hoặc
      - vật RỜI chỗ nằm > MOVE_RATIO (vẫn hở 1 phần, đang bị nhấc đi).
    Thả xuống khi vật xuất hiện lại / dừng lại và NẰM YÊN >= PLACE_CONFIRM_S.
    Mất ở sát mép hình -> "ra khỏi khung", không nhận lại mã.

    Vật đi đâu (đường đi realtime, ưu tiên từ trên xuống):
      - YOLO thấy vật: lấy vị trí từ YOLO. Lúc vật nằm yên, thấy rõ -> học
        ngưỡng màu HSV của vật (ColorModel).
      - YOLO không thấy: tìm vật bằng THRESHOLD màu quanh vị trí cuối (bị kẹp,
        nhấc lên, nghiêng vẫn còn hở 1 phần màu là bám được).
      - Bị che hết: nếu model có lớp tay gắp (GRIPPER_NAMES) thì bám theo tay
        gắp đang giữ vật -> vị trí vật = vị trí tay gắp + độ lệch lúc cầm.
        Không có tay gắp -> chỉ biết chỗ bị gắp và chỗ thả.

    Giữ mã OBJ: khi YOLO thấy một khung mới (track mới), nếu ngay đó vừa có
    vật cùng loại mất hình (vd. phần hở của vật đang bị kẹp) thì nhận lại mã
    vật đó; nếu không, và đang có vật bị gắp, thì đó là vật được thả xuống.
    """

    PICK_CONFIRM_S = 0.7    # mất bao lâu thì tính là bị gắp
    PLACE_CONFIRM_S = 0.7   # nằm yên bao lâu thì tính là đã thả
    STILL_RATIO = 0.02      # dịch < 2% đường chéo khung hình = nằm yên
    MOVE_RATIO = 0.06       # rời chỗ nằm > 6% đường chéo = bị nhấc đi
    NEAR_RATIO = 0.15       # khung mới cách chỗ vật vừa mất < 15% = cùng vật
    GRIP_RATIO = 0.25       # tay gắp cách vật < 25% đường chéo = đang giữ vật
    EDGE_MARGIN = 0.03      # cách mép < 3% = coi như đi ra khỏi khung
    MIN_SEEN_S = 0.5        # thấy < 0.5s rồi mất = nhận diện nhầm, bỏ qua
    HOLD_TIMEOUT_S = 120    # gắp quá lâu không thả -> bỏ theo dõi
    TRAIL_KEEP_S = 3.0      # giữ vệt đường đi trên hình 3s sau khi thả
    HEADING_S = 0.4         # tính hướng đi từ 0.4s gần nhất
    LEARN_CONF = 0.6        # YOLO chắc >= 0.6 mới học màu
    LEARN_EVERY_S = 1.0     # học lại màu mỗi 1s (ánh sáng thay đổi)
    SEARCH_SPEED = 1.0      # cửa sổ tìm màu nở 1 đường chéo/giây khi mất dấu
    SEARCH_MAX = 2.0        # ... nhưng nở tối đa 2 lần đường chéo vật

    # ON: nằm yên | MOVING: đang bị gắp, vẫn thấy | PICKED: đang bị gắp,
    # không thấy | LEFT: ra khỏi khung
    ON, MOVING, PICKED, LEFT = "on", "moving", "picked", "left"

    def __init__(self):
        self.objects = {}   # obj_id -> dict trạng thái
        self.events = []    # sự kiện chưa được lấy
        self.size = (1, 1)
        # Vùng nhìn thấy (x1, y1, x2, y2) px: ROI khi che đen ngoài ROI,
        # None = cả khung hình. Vật mất ở sát mép vùng này = ra khỏi khung.
        self.bounds = None
        self.exclude_zone = None   # Out_Zone (px): không bám màu vào đây
        self.grippers = []  # khung tay gắp ở frame gần nhất

        # Threshold màu
        self.color_enabled = True
        self.skin_filter = True     # tay (màu da) -> thay bằng nền
        self.shadow_filter = True   # bóng đổ -> thay bằng nền
        self.bg_model = None        # BackgroundModel (dùng chung với GUI)
        self.refine_enabled = True  # YOLO thấy vật -> toạ độ lấy theo threshold
        self.locked = set()         # obj_id đang bám bằng ThresholdTracker
        self.models = {}        # obj_id -> ColorModel
        self.class_models = {}  # tên lớp -> ColorModel (dự phòng)
        self.debug = []         # (x0, y0, mask) các vùng threshold frame này

        # Làm mướt toạ độ (Kalman + EMA)
        self.smooth_enabled = True
        self.smoother = BoxSmoother()
        self.smoothed = {}      # obj_id -> box đã làm mướt ở frame này

    def reset(self):
        self.objects.clear()
        self.smoother.reset()
        self.smoothed = {}
        self.grippers = []
        self.models.clear()
        self.debug = []

    def model_for(self, oid, name):
        m = self.models.get(oid) or self.class_models.get(name)
        return m if m is not None and m.reliable else None

    def _learn(self, frame, dets, now):
        """Học màu từ vật đang nằm yên, YOLO thấy rõ."""
        for name, conf, box, oid in dets:
            o = self.objects.get(oid)
            if (not oid or o is None or o["state"] != self.ON
                    or oid in self.locked
                    or conf < self.LEARN_CONF
                    or now - o.get("learned_at", -1e9) < self.LEARN_EVERY_S):
                continue
            o["learned_at"] = now
            m = ColorModel.learn(frame, box)
            if m is None:
                continue
            old = self.models.get(oid)
            if m.reliable or old is None or not old.reliable:
                self.models[oid] = m
            if m.reliable:
                self.class_models[name] = m

    def _color_locate(self, frame, seen, now):
        """Vật YOLO không thấy -> tìm bằng threshold màu. Thêm vào `seen`.
        Trả về tập obj_id tìm được bằng màu."""

        found = set()
        self.debug = []
        diag = self._diag()
        taken = [box for _, box in seen.values()]   # khung vật khác
        bg = self.bg_model.get(frame.shape) if self.bg_model else None

        for oid, o in self.objects.items():

            if oid in seen or o["state"] not in (self.ON, self.MOVING,
                                                 self.PICKED):
                continue
            if oid in self.locked:
                continue   # ThresholdTracker đang tìm vật này rồi
            model = self.model_for(oid, o["name"])
            if model is None:
                continue

            bw = o["box"][2] - o["box"][0]
            bh = o["box"][3] - o["box"][1]
            lost_s = now - o["last_seen"]
            # Nở cửa sổ tìm theo thời gian mất dấu, nhưng tối đa 2 lần cỡ
            # vật: nở quá rộng sẽ bám nhầm sang vật / nền cùng màu ở xa
            obj_diag = (bw * bw + bh * bh) ** 0.5
            extra = min(self.SEARCH_MAX * obj_diag,
                        self.SEARCH_SPEED * diag * lost_s)

            r = model.locate(frame, self._position(o), (bw, bh), extra, taken,
                             hide_skin=self.skin_filter, bg=bg,
                             remove_shadow=self.shadow_filter)
            if r is None:
                continue

            box, c, dbg = r
            if ((self.bounds and not point_in_rect(c, self.bounds))
                    or point_in_rect(c, self.exclude_zone)):
                continue   # ngoài In_Zone / trong Out_Zone -> bỏ
            self.debug.append(dbg)
            seen[oid] = (o["name"], tuple(int(v) for v in box))
            taken.append(box)
            found.add(oid)

        return found

    def _refine(self, frame, seen, skip):
        """Thay khung YOLO bằng khung threshold (nếu đã học màu và tin
        được). Sửa `seen` tại chỗ. Trả về tập obj_id đã thay."""

        bg = self.bg_model.get(frame.shape) if self.bg_model else None
        boxes = {oid: box for oid, (_, box) in seen.items()}
        done = set()
        for oid, (name, box) in list(seen.items()):
            if oid in skip or oid in self.locked:
                continue
            model = self.model_for(oid, name)
            if model is None:
                continue
            others = [b for o2, b in boxes.items() if o2 != oid]
            r = model.refine(frame, box, others, hide_skin=self.skin_filter,
                             bg=bg, remove_shadow=self.shadow_filter)
            if r is not None:
                seen[oid] = (name, r)
                done.add(oid)
        return done

    @staticmethod
    def _center(box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    @staticmethod
    def _dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def _diag(self):
        w, h = self.size
        return (w * w + h * h) ** 0.5

    def _position(self, o):
        """Vị trí (tâm) tốt nhất đang biết của vật."""
        if o["state"] == self.PICKED and o.get("est"):
            return o["est"]
        return self._center(o["box"])

    def claim(self, name, box, seen_ids):
        """Track mới xuất hiện -> mã OBJ cũ nên nhận lại (hoặc None).
        seen_ids: các mã đã khớp với track cũ trong frame này."""

        c = self._center(box)
        near_px = self.NEAR_RATIO * self._diag()

        # 1) Vật cùng loại vừa mất hình ở ngay gần đó (vd. phần hở khi bị kẹp)
        near = [
            (self._dist(c, self._center(o["box"])), oid)
            for oid, o in self.objects.items()
            if oid not in seen_ids and o["name"] == name
            and o["state"] in (self.ON, self.MOVING)
        ]
        near = [n for n in near if n[0] < near_px]
        if near:
            return min(near)[1]

        # 2) Vật cùng loại đang bị gắp -> chính nó vừa hiện lại / được thả.
        #    Biết vị trí (nhờ tay gắp) thì chọn vật gần nhất, không thì chọn
        #    vật bị gắp gần đây nhất.
        picked = [
            (self._dist(c, self._position(o)) if o.get("est") else 1e9,
             -o["picked_at"], oid)
            for oid, o in self.objects.items()
            if oid not in seen_ids and o["name"] == name
            and o["state"] in (self.PICKED, self.MOVING)
        ]
        if picked:
            return min(picked)[2]

        return None

    def _event(self, oid, o, kind, box, **extra):
        self.events.append({
            "time": time.time(), "obj_id": oid, "name": o["name"],
            "kind": kind, "box": box, "size": self.size, **extra,
        })

    # ---------- Đường đi ----------

    def _start_trip(self, o, now):
        """Bắt đầu bị gắp: ghi điểm xuất phát. Tay gắp (nếu có) đã được gắn
        từ lúc vật bắt đầu mất hình, nên giữ nguyên."""
        o["from_box"] = o["rest_box"]
        o["path"] = [(now,) + o["rest"]]
        o["dropped_at"] = None
        if o.get("est"):
            self._add_point(o, now, o["est"])
        elif not o.get("grip"):
            self._link_gripper(o, self._center(o["box"]))

    def _follow_gripper(self, o):
        """Vật không thấy: bám theo tay gắp đã gắn. Trả về True nếu cập nhật
        được vị trí ước tính."""
        if o.get("grip"):
            g = self._nearest_gripper(o["grip"])
            if g:
                o["grip"] = g
                off = o["grip_off"] or (0, 0)
                o["est"] = (g[0] + off[0], g[1] + off[1])
                return True
            return False
        # Vừa mất hình: tay gắp lúc này còn ở ngay trên vật -> gắn vào
        self._link_gripper(o, self._center(o["box"]))
        if o.get("grip"):
            o["est"] = self._center(o["box"])
        return False

    def _nearest_gripper(self, point):
        best = None
        for g in self.grippers:
            d = self._dist(point, self._center(g))
            if d < self.GRIP_RATIO * self._diag() and (best is None or d < best[0]):
                best = (d, self._center(g))
        return best[1] if best else None

    def _link_gripper(self, o, obj_c):
        g = self._nearest_gripper(obj_c)
        if g:
            o["grip"] = g
            o["grip_off"] = (obj_c[0] - g[0], obj_c[1] - g[1])

    def _add_point(self, o, now, p):
        path = o["path"]
        if self._dist(path[-1][1:], p) > 2:
            path.append((now,) + tuple(p))
            if len(path) > 600:
                del path[1:len(path) - 599]   # giữ điểm xuất phát

    def _path_length(self, o):
        pts = [p[1:] for p in o.get("path", [])]
        return sum(self._dist(a, b) for a, b in zip(pts, pts[1:]))

    # ---------- Cập nhật mỗi frame ----------

    def update(self, dets, size, now=None, grippers=(), frame=None):
        """dets: list (name, conf, box, obj_id). size: (w, h) của frame.
        grippers: list khung tay gắp. frame: ảnh BGR (để dùng threshold màu).
        Trả về {obj_id: trạng thái}."""

        now = time.monotonic() if now is None else now
        self.size = size
        self.grippers = list(grippers)
        w, h = size
        diag = self._diag()
        still_px = self.STILL_RATIO * diag
        move_px = self.MOVE_RATIO * diag

        seen = {}
        for name, conf, box, oid in dets:
            if oid:
                seen[oid] = (name, box)

        # YOLO không thấy -> tìm bằng threshold màu
        color_seen = set()
        if frame is not None and self.color_enabled:
            color_seen = self._color_locate(frame, seen, now)
        else:
            self.debug = []

        # YOLO thấy vật -> dùng threshold màu để lấy toạ độ chính xác
        refined = set()
        if frame is not None and self.color_enabled and self.refine_enabled:
            refined = self._refine(frame, seen, color_seen)

        # Làm mướt toạ độ trước khi xét gắp / thả và vẽ đường đi
        if self.smooth_enabled:
            seen = {
                oid: (name, self.smoother.update(oid, box, now, diag))
                for oid, (name, box) in seen.items()
            }
            self.smoother.prune(now)
        else:
            self.smoother.reset()
        self.smoothed = {oid: box for oid, (_, box) in seen.items()}

        for oid, (name, box) in seen.items():

            c = self._center(box)
            o = self.objects.get(oid)
            if o is not None:
                o["src"] = ("mau" if oid in color_seen
                            else "yolo+thr" if oid in refined else "yolo")

            if o is None or o["state"] == self.LEFT:
                # Vật mới: coi như đang nằm ở đây
                self.objects[oid] = {
                    "name": name, "state": self.ON, "box": box,
                    "rest": c, "rest_box": box, "last_seen": now,
                    "first_seen": now, "picked_at": 0.0,
                    "anchor": c, "still_since": now,
                    "path": [], "dropped_at": None, "est": None,
                }
                continue

            if o["state"] == self.ON:
                if self._dist(c, o["rest"]) > move_px:
                    # Rời chỗ nằm khi vẫn còn thấy -> đang bị nhấc đi
                    o["state"], o["picked_at"] = self.MOVING, now
                    o["anchor"], o["still_since"] = c, now
                    o["box"] = box
                    self._start_trip(o, now)
                    self._event(oid, o, "pick", o["rest_box"])

            elif o["state"] == self.PICKED:
                # Thấy lại: có thể vẫn còn bị kẹp, chờ nằm yên mới tính thả
                o["state"], o["est"] = self.MOVING, None
                o["anchor"], o["still_since"] = c, now

            elif o["state"] == self.MOVING:
                if self._dist(c, o["anchor"]) > still_px:
                    o["anchor"], o["still_since"] = c, now   # còn di chuyển
                elif now - o["still_since"] >= self.PLACE_CONFIRM_S:
                    o["state"], o["rest"], o["rest_box"] = self.ON, c, box
                    o["dropped_at"] = now
                    self._add_point(o, now, c)
                    self._event(
                        oid, o, "drop", box,
                        from_box=o.get("from_box"),
                        path_px=self._path_length(o),
                    )

            if o["state"] == self.ON:
                # Đang nằm yên, thấy rõ -> không gắn với tay gắp nào
                o["grip"] = o["grip_off"] = o["est"] = None

            if o["state"] == self.MOVING:
                self._add_point(o, now, c)
                # Vẫn thấy vật -> cập nhật tay gắp đang giữ và độ lệch
                if o.get("grip"):
                    g = self._nearest_gripper(o["grip"])
                    if g:
                        o["grip"] = g
                        o["grip_off"] = (c[0] - g[0], c[1] - g[1])
                else:
                    self._link_gripper(o, c)

            o["box"], o["last_seen"] = box, now

        if frame is not None and self.color_enabled:
            self._learn(frame, dets, now)

        for oid, o in list(self.objects.items()):

            if oid in seen:
                continue

            # Không thấy vật: bám theo tay gắp (nếu model có lớp tay gắp)
            followed = (
                self._follow_gripper(o)
                if o["state"] in (self.ON, self.MOVING, self.PICKED)
                else False
            )

            if o["state"] in (self.ON, self.MOVING):
                if now - o["last_seen"] < self.PICK_CONFIRM_S:
                    continue
                if (o["state"] == self.ON
                        and o["last_seen"] - o["first_seen"] < self.MIN_SEEN_S):
                    del self.objects[oid]   # chỉ thấy thoáng qua -> bỏ
                    continue
                x1, y1, x2, y2 = o["box"]
                mx, my = self.EDGE_MARGIN * w, self.EDGE_MARGIN * h
                bx1, by1, bx2, by2 = self.bounds or (0, 0, w, h)
                at_edge = (x1 <= bx1 + mx or y1 <= by1 + my
                           or x2 >= bx2 - mx or y2 >= by2 - my)

                if at_edge and not o.get("grip"):
                    o["state"] = self.LEFT
                    self._event(oid, o, "left", o["box"])
                elif o["state"] == self.ON:
                    o["state"], o["picked_at"] = self.PICKED, now
                    self._start_trip(o, now)
                    self._event(oid, o, "pick", o["rest_box"])
                else:
                    o["state"] = self.PICKED   # đã báo gắp lúc bắt đầu nhấc

            if o["state"] == self.PICKED:
                if followed and o.get("path"):
                    self._add_point(o, now, o["est"])

                if now - o["picked_at"] > self.HOLD_TIMEOUT_S:
                    o["state"] = self.LEFT
                    self._event(oid, o, "timeout", o["box"])

        return {oid: o["state"] for oid, o in self.objects.items()}

    # ---------- Kết quả để vẽ ----------

    def heading(self, o):
        """Vector hướng đi (dx, dy) trong HEADING_S giây gần nhất, hoặc None."""
        path = o.get("path") or []
        if len(path) < 2:
            return None
        t_end, *p_end = path[-1]
        p_start = path[0][1:]
        for t, *p in reversed(path):
            p_start = p
            if t_end - t >= self.HEADING_S:
                break
        dx, dy = p_end[0] - p_start[0], p_end[1] - p_start[1]
        if (dx * dx + dy * dy) ** 0.5 < self.STILL_RATIO * self._diag():
            return None
        return dx, dy

    def trips(self, now=None):
        """Vật đang bị gắp / vừa thả: thông tin để vẽ đường đi.
        Mỗi phần tử: dict(obj_id, name, state, path, from_box, est_box,
        heading)."""

        now = time.monotonic() if now is None else now
        out = []

        for oid, o in self.objects.items():

            active = o["state"] in (self.MOVING, self.PICKED)
            recent = (o.get("dropped_at") is not None
                      and now - o["dropped_at"] < self.TRAIL_KEEP_S)
            if not (active or recent) or not o.get("path"):
                continue

            est_box, src = None, None
            if o["state"] == self.PICKED:
                bw = o["box"][2] - o["box"][0]
                bh = o["box"][3] - o["box"][1]
                if o.get("est"):
                    ex, ey = o["est"]
                    est_box = (int(ex - bw / 2), int(ey - bh / 2),
                               int(ex + bw / 2), int(ey + bh / 2))
                    src = "tay gap"
            elif active and o.get("src") == "mau" and now - o["last_seen"] < 0.5:
                est_box, src = o["box"], "mau"   # YOLO mất, threshold bám được

            m = self.models.get(oid)
            out.append({
                "obj_id": oid, "name": o["name"], "state": o["state"],
                "path": [p[1:] for p in o["path"]],
                "from_box": o.get("from_box"),
                "est_box": est_box,
                "src": src,
                "heading": self.heading(o) if active else None,
                "color": m.desc if m else None,
            })

        return out

    def pop_events(self):
        ev, self.events = self.events, []
        return ev


class ThresholdTracker:
    """Bám vật bằng THRESHOLD sau khi YOLO đã nhận diện + học được màu.

    - YOLO thấy vật, màu đã học (dùng được) -> "khoá" vật vào tracker này.
    - Từ đó YOLO bỏ qua vật đó; mỗi frame camera (luồng riêng, realtime)
      tìm vật quanh vị trí cũ (có dự đoán theo vận tốc) bằng threshold màu,
      sau khi thay tay / bóng bằng nền.
    - Toạ độ = TÂM DIỆN TÍCH (trọng tâm theo moments) các điểm lọt ngưỡng.
    - Mất dấu > LOST_S giây (bị che hết, ra khỏi In_Zone...) -> bỏ khoá,
      YOLO nhận lại vật.
    """

    LOST_S = 1.0          # mất dấu bao lâu thì trả vật về cho YOLO
    SEARCH = 0.6          # cửa sổ tìm = khung vật nới thêm 60% mỗi bên
    SEARCH_LOST = 1.0     # mất dấu: nở thêm 1 lần cỡ vật mỗi giây
    KEEP_IN_BOX = 0.3     # mảng màu có >= 30% nằm trong khung dự đoán mới lấy
    MIN_AREA = 0.15       # tổng diện tích >= 15% lúc học mới tính là thấy
    VEL_ALPHA = 0.5       # EMA vận tốc

    def __init__(self):
        self.tracks = {}      # obj_id -> dict
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.pending = None   # (frame, in_zone)
        self.bg_model = None
        self.hide_skin = True
        self.remove_shadow = True
        self.fps = 0.0
        self._fps_n, self._fps_t = 0, time.perf_counter()
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    # ---------- API (gọi từ luồng khác) ----------

    def submit(self, frame, in_zone=None):
        with self.lock:
            self.pending = (frame, in_zone)
        self.event.set()

    def lock_object(self, oid, name, model, box):
        """Khoá vật vào tracker (bỏ qua nếu đã khoá)."""
        with self.lock:
            if oid in self.tracks:
                return
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            self.tracks[oid] = {
                "name": name, "model": model, "box": tuple(box),
                "center": c, "area": 0, "vel": (0.0, 0.0),
                "t": time.monotonic(), "seen": time.monotonic(),
                "found": False,
            }

    def get(self):
        """{obj_id: (name, box, tâm diện tích (x, y), diện tích px, còn thấy)}"""
        with self.lock:
            return {oid: (t["name"], t["box"], t["center"], t["area"],
                          t["found"])
                    for oid, t in self.tracks.items()}

    def locked_ids(self):
        with self.lock:
            return set(self.tracks)

    def clear(self):
        with self.lock:
            self.tracks.clear()
            self.pending = None

    def stop(self):
        self.running = False
        self.event.set()

    # ---------- Xử lý ----------

    def _worker(self):
        while self.running:
            self.event.wait(timeout=0.5)
            self.event.clear()
            with self.lock:
                job, self.pending = self.pending, None
                tracks = dict(self.tracks)
            if job is None or not tracks:
                continue
            frame, in_zone = job
            now = time.monotonic()
            bg = self.bg_model.get(frame.shape) if self.bg_model else None

            results, boxes = {}, {oid: t["box"] for oid, t in tracks.items()}
            for oid, t in tracks.items():
                others = [b for o2, b in boxes.items() if o2 != oid]
                results[oid] = self._track(frame, t, now, bg, others)

            with self.lock:
                for oid, r in results.items():
                    t = self.tracks.get(oid)
                    if t is None:
                        continue
                    if r is None:
                        t["found"] = False
                        if now - t["seen"] > self.LOST_S:
                            del self.tracks[oid]
                        continue
                    box, c, area = r
                    if in_zone is not None and not point_in_rect(c, in_zone):
                        del self.tracks[oid]   # ra khỏi In_Zone
                        continue
                    dt = max(now - t["t"], 1e-3)
                    vx = (c[0] - t["center"][0]) / dt
                    vy = (c[1] - t["center"][1]) / dt
                    a = self.VEL_ALPHA
                    t["vel"] = (t["vel"][0] + a * (vx - t["vel"][0]),
                                t["vel"][1] + a * (vy - t["vel"][1]))
                    t.update(box=box, center=c, area=area, t=now, seen=now,
                             found=True)

            self._fps_n += 1
            tp = time.perf_counter()
            if tp - self._fps_t >= 1.0:
                self.fps = self._fps_n / (tp - self._fps_t)
                self._fps_n, self._fps_t = 0, tp

    def _track(self, frame, t, now, bg, others):
        """Tìm vật trong frame. Trả về (box, tâm diện tích, diện tích) / None."""

        model = t["model"]
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = t["box"]
        bw, bh = max(x2 - x1, 4), max(y2 - y1, 4)
        dt = min(now - t["t"], self.LOST_S)
        # Dự đoán vị trí theo vận tốc
        px = (x1 + x2) / 2 + t["vel"][0] * dt
        py = (y1 + y2) / 2 + t["vel"][1] * dt
        grow = self.SEARCH + self.SEARCH_LOST * max(0.0, now - t["seen"])
        hw, hh = bw * (0.5 + grow), bh * (0.5 + grow)
        wx1, wy1 = int(max(0, px - hw)), int(max(0, py - hh))
        wx2, wy2 = int(min(fw, px + hw)), int(min(fh, py + hh))
        if wx2 - wx1 < 6 or wy2 - wy1 < 6:
            return None

        crop = frame[wy1:wy2, wx1:wx2]
        bg_crop = None if bg is None else bg[wy1:wy2, wx1:wx2]
        crop = clean_image(crop, bg_crop, self.hide_skin, self.remove_shadow)
        m = model.mask(cv2.cvtColor(cv2.medianBlur(crop, 3),
                                    cv2.COLOR_BGR2HSV))

        # Khung dự đoán (toạ độ trong cửa sổ), nới 25%
        ex, ey = bw * 0.75, bh * 0.75
        pb = (px - ex - wx1, py - ey - wy1, px + ex - wx1, py + ey - wy1)

        # Phần của vật khác đang khoá (ngoài khung dự đoán) -> bỏ
        for ob in others:
            ox1, oy1 = max(0, int(ob[0] - wx1)), max(0, int(ob[1] - wy1))
            ox2, oy2 = int(ob[2] - wx1), int(ob[3] - wy1)
            if ox2 > 0 and oy2 > 0:
                m[oy1:max(oy1, oy2), ox1:max(ox1, ox2)] = 0

        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        keep = []
        bx1, by1 = max(0, int(pb[0])), max(0, int(pb[1]))
        bx2, by2 = max(bx1, int(pb[2])), max(by1, int(pb[3]))
        inside = lab[by1:by2, bx1:bx2]
        in_cnt = np.bincount(inside.ravel(), minlength=n) if inside.size else np.zeros(n)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if a < 0.02 * model.area:
                continue
            if in_cnt[i] >= self.KEEP_IN_BOX * a:
                keep.append(i)
        if not keep:
            return None

        sel = np.isin(lab, keep).astype(np.uint8)
        area = int(sel.sum())
        if area < self.MIN_AREA * model.area:
            return None

        # Tâm diện tích (trọng tâm) các điểm lọt ngưỡng
        mo = cv2.moments(sel, binaryImage=True)
        c = (wx1 + mo["m10"] / mo["m00"], wy1 + mo["m01"] / mo["m00"])

        ys, xs = np.nonzero(sel)
        cx1, cy1 = wx1 + xs.min(), wy1 + ys.min()
        cx2, cy2 = wx1 + xs.max() + 1, wy1 + ys.max() + 1
        part = model.part
        if part and part[2] - part[0] > 0.1 and part[3] - part[1] > 0.1:
            ow = (cx2 - cx1) / (part[2] - part[0])
            oh = (cy2 - cy1) / (part[3] - part[1])
            ox, oy = cx1 - part[0] * ow, cy1 - part[1] * oh
            box = (int(round(ox)), int(round(oy)),
                   int(round(ox + ow)), int(round(oy + oh)))
        else:
            box = (int(cx1), int(cy1), int(cx2), int(cy2))
        return box, c, area


class ObjectDetector:
    """Chạy YOLO trên luồng riêng, luôn xử lý frame mới nhất.
    Chỉ trả về danh sách khung; GUI tự vẽ lên frame mới nhất để video
    không bị chậm theo tốc độ nhận diện."""

    def __init__(self, model_path):

        self.model_path = model_path
        self.model = None

        self.conf = 0.5

        self.pending_frame = None
        # list (name, conf, (x1, y1, x2, y2) pixel, obj_id) hoặc None khi
        # chưa có. obj_id = "OBJ-0001"... (None nếu tracker chưa xác nhận)
        self.detections = None
        self.infer_ms = 0.0
        self.status = "Loading model..."

        # track id của ByteTrack -> mã OBJ-xxxx. Số đếm không quay lại
        # khi reset tracker nên mã không bao giờ bị trùng trong 1 phiên.
        self.obj_ids = {}
        self.next_obj = 1
        self.reset_tracker = False

        # Trạng thái gắp / thả của từng vật
        self.picks = PickTracker()
        self.trips = []     # vật đang bị gắp: đường đi, vị trí ước tính
        self.grippers = []  # khung tay gắp (nếu model có lớp tay gắp)
        self.masks = []     # vùng threshold màu (x0, y0, mask) để xem thử
        self.color_desc = {}  # obj_id -> (mô tả ngưỡng HSV, dùng được không)
        self.color_models = []  # ColorModel dùng được (để xem ảnh threshold)
        self.pending_zones = (None, None)
        self.in_zone = self.out_zone = None
        self.events = []    # sự kiện gắp/thả chưa được GUI lấy

        self.lock = threading.Lock()
        self.event = threading.Event()

        # Bám bằng threshold sau khi detect (luồng riêng, chạy mỗi frame)
        self.thr = ThresholdTracker()
        self.thr_enabled = True

        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit(self, frame, in_zone=None, out_zone=None):
        """in_zone: In_Zone (px) - chỉ giữ vật có tâm trong vùng này.
        out_zone: Out_Zone (px) - bỏ vật có tâm trong vùng này. None = không."""

        with self.lock:
            self.pending_frame = frame
            self.pending_zones = (in_zone, out_zone)
        self.event.set()
        if self.thr_enabled:
            self.thr.submit(frame, in_zone)

    def get_result(self):

        """(dets, infer_ms, trips, grippers, masks). dets: list (name, conf,
        box, obj_id, trạng thái) hoặc None. trips: xem PickTracker.trips().
        masks: vùng threshold màu (x0, y0, mask)."""

        with self.lock:
            return (self.detections, self.infer_ms, list(self.trips),
                    list(self.grippers), list(self.masks))

    def set_color_tracking(self, enabled):
        self.picks.color_enabled = enabled

    def set_skin_filter(self, enabled):
        self.picks.skin_filter = enabled

    def set_shadow_filter(self, enabled):
        self.picks.shadow_filter = enabled

    def set_refine(self, enabled):
        self.picks.refine_enabled = enabled

    def set_threshold_tracking(self, enabled):
        """Bật: vật đã detect + học màu thì bám bằng threshold, bỏ YOLO."""
        self.thr_enabled = enabled
        if not enabled:
            self.thr.clear()

    def set_bg_model(self, bg_model):
        self.picks.bg_model = bg_model
        self.thr.bg_model = bg_model

    def set_smoothing(self, enabled):
        self.picks.smooth_enabled = enabled

    def pop_events(self):

        with self.lock:
            ev, self.events = self.events, []
        return ev

    def clear(self):

        with self.lock:
            self.pending_frame = None
            self.detections = None
            self.trips = []
            self.grippers = []
            self.masks = []
            # Hình bị gián đoạn -> bắt đầu theo dõi lại từ đầu
            self.reset_tracker = True
        self.thr.clear()

    def _assign_ids(self, raw):
        """raw: list (name, conf, box, track_id) -> thêm obj_id.
        Lượt 1: track đã biết giữ mã cũ. Lượt 2: track mới nhận lại mã của
        vật vừa mất hình gần đó / vật đang bị gắp, nếu không thì cấp mã mới."""

        known = [
            (name, box) for name, _, box, tid in raw
            if tid is not None and tid in self.obj_ids
        ]
        seen = {
            self.obj_ids[tid] for _, _, _, tid in raw
            if tid is not None and tid in self.obj_ids
        }

        dets = []
        for name, conf, box, tid in raw:

            if tid is None:
                oid = None
            elif tid in self.obj_ids:
                oid = self.obj_ids[tid]
            elif any(n == name and box_iou(box, b) > DUPLICATE_IOU
                     for n, b in known):
                # Khung mới chồng lên vật đã có (vd. 1 vật bị che 1 phần
                # sinh ra 2 khung) -> khung trùng, bỏ qua
                continue
            else:
                oid = self.picks.claim(name, box, seen)
                if oid is None:
                    oid = f"OBJ-{self.next_obj:04d}"
                    self.next_obj += 1
                self.obj_ids[tid] = oid
                seen.add(oid)

            dets.append((name, conf, box, oid))

        return dets

    def _do_reset_tracker(self):

        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()
        self.obj_ids.clear()
        self.picks.reset()

    def _worker(self):

        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            write_tracker_config()
            self.status = "Ready"
        except Exception as e:
            self.status = f"Model error: {e}"
            print(self.status)
            return

        while self.running:

            self.event.wait(timeout=0.5)
            self.event.clear()

            with self.lock:
                frame = self.pending_frame
                self.pending_frame = None
                self.in_zone, self.out_zone = self.pending_zones
                # Vật mất ở sát mép In_Zone = ra khỏi vùng
                self.picks.bounds = self.in_zone
                self.picks.exclude_zone = self.out_zone
                reset = self.reset_tracker
                self.reset_tracker = False

            if reset:
                self._do_reset_tracker()

            if frame is None:
                continue

            t0 = time.perf_counter()
            # track(persist=True): ByteTrack nối khung giữa các frame liên
            # tiếp -> mỗi vật thể giữ nguyên ID khi di chuyển
            results = self.model.track(
                frame,
                conf=self.conf,
                persist=True,
                tracker=TRACKER_CFG,
                verbose=False
            )
            dt = (time.perf_counter() - t0) * 1000

            r = results[0]
            boxes = r.boxes
            track_ids = (
                boxes.id.int().tolist() if boxes.id is not None
                else [None] * len(boxes)
            )

            raw, grippers = [], []
            for xyxy, c, conf, tid in zip(
                boxes.xyxy.tolist(),
                boxes.cls.tolist(),
                boxes.conf.tolist(),
                track_ids
            ):
                name = r.names[int(c)]
                box = tuple(map(int, xyxy))
                c_ = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                if is_gripper(name):
                    grippers.append(box)   # tay gắp: không cấp mã OBJ
                elif ((self.in_zone is None or point_in_rect(c_, self.in_zone))
                      and not point_in_rect(c_, self.out_zone)):
                    raw.append((name, conf, box, tid))   # chỉ vật trong In_Zone

            h, w = frame.shape[:2]
            self.picks.size = (w, h)

            # Vật đang bám bằng threshold: bỏ qua YOLO cho vật đó (khung
            # YOLO có tâm nằm trong khung threshold = cùng vật)
            locked = self.thr.get() if self.thr_enabled else {}
            if locked:
                raw = [
                    d for d in raw
                    if not any(point_in_rect(((d[2][0] + d[2][2]) / 2,
                                              (d[2][1] + d[2][3]) / 2), tb)
                               for _, tb, _, _, _ in locked.values())
                ]
            dets = self._assign_ids(raw)
            # Toạ độ vật đã khoá lấy từ threshold (conf -1 = "THR")
            dets += [(name, -1.0, tb, oid)
                     for oid, (name, tb, _, _, found) in locked.items()
                     if found]
            self.picks.locked = set(locked)
            states = self.picks.update(
                dets, (w, h), grippers=grippers, frame=frame
            )

            # Vật YOLO thấy + đã học màu dùng được -> khoá sang threshold
            if self.thr_enabled:
                self.thr.hide_skin = self.picks.skin_filter
                self.thr.remove_shadow = self.picks.shadow_filter
                for name, conf, box, oid in dets:
                    if not oid or oid in locked or conf < 0:
                        continue
                    model = self.picks.models.get(oid)
                    if model is not None and model.reliable:
                        self.thr.lock_object(oid, name, model, box)
            # Khung hiển thị lấy toạ độ đã làm mướt (Kalman + EMA)
            dets = [
                (n, c, self.picks.smoothed.get(oid, box), oid, states.get(oid))
                for n, c, box, oid in dets
            ]
            dt = (time.perf_counter() - t0) * 1000   # gồm cả threshold màu

            with self.lock:
                self.detections = dets
                self.infer_ms = dt
                self.trips = self.picks.trips()
                self.grippers = grippers
                self.masks = self.picks.debug
                self.color_desc = {
                    oid: (m.desc, m.reliable)
                    for oid, m in self.picks.models.items()
                    if oid in self.picks.objects
                }
                self.color_models = [
                    m for oid, m in self.picks.models.items()
                    if oid in self.picks.objects and m.reliable
                ] or [m for m in self.picks.class_models.values()
                      if m.reliable]
                self.events += self.picks.pop_events()

    def stop(self):

        self.running = False
        self.event.set()
        self.thr.stop()


# ---------- Augmentation khi tạo mẫu ----------

# Ảnh augment lưu cạnh ảnh gốc với hậu tố _augN (vd. xxx_aug1.jpg).
# Khi chia train/val: chỉ ảnh gốc được chia; ảnh augment đi theo ảnh gốc
# vào TRAIN, ảnh gốc nằm ở val thì bỏ bản augment (tránh val "nhìn thấy"
# biến thể của chính nó -> điểm val ảo).
AUG_RE = re.compile(r"_aug\d+$")

AUG_FLIP = True          # lật ngang (tắt nếu hướng trái/phải của vật quan trọng)
AUG_SCALE = (0.8, 1.2)   # phóng to / thu nhỏ
AUG_SHIFT = 0.1          # dịch tối đa 10% khung hình
AUG_ROTATE = 8           # xoay tối đa +-8 độ (khung = bao của 4 góc đã xoay)
AUG_HUE = 4              # lệch Hue tối đa (giữ màu vật gần như cũ)
AUG_SAT = (0.7, 1.3)
AUG_VAL = (0.6, 1.4)     # sáng / tối
AUG_BLUR_P = 0.3         # xác suất làm nhoè (giả lập rung, mất nét)
AUG_NOISE_P = 0.3        # xác suất thêm nhiễu hạt
AUG_CUTOUT_P = 0.4       # xác suất che 1 phần vật (giả lập tay gắp che)
AUG_MIN_VISIBLE = 0.4    # khung bị cắt mép còn < 40% thì bỏ nhãn đó
AUG_FILL = (114, 114, 114)   # màu phần trống sau khi dịch / xoay


def augment_sample(img, labels, rng):
    """img BGR, labels list (cls, cx, cy, bw, bh) chuẩn hoá 0..1.
    Trả về (ảnh mới, nhãn mới) cùng định dạng."""

    h, w = img.shape[:2]

    # --- Hình học: lật, xoay, phóng, dịch (1 ma trận affine) ---
    flip = AUG_FLIP and rng.random() < 0.5
    angle = rng.uniform(-AUG_ROTATE, AUG_ROTATE)
    scale = rng.uniform(*AUG_SCALE)
    tx = rng.uniform(-AUG_SHIFT, AUG_SHIFT) * w
    ty = rng.uniform(-AUG_SHIFT, AUG_SHIFT) * h

    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    if flip:   # lật trước rồi mới affine: x -> w - x
        M = M @ np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]], float)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=AUG_FILL)

    boxes = []
    for c, cx, cy, bw, bh in labels:
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]])
        t = pts @ M.T
        nx1, ny1 = t[:, 0].min(), t[:, 1].min()
        nx2, ny2 = t[:, 0].max(), t[:, 1].max()
        full = (nx2 - nx1) * (ny2 - ny1)
        cx1, cy1 = max(0, nx1), max(0, ny1)
        cx2, cy2 = min(w, nx2), min(h, ny2)
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            continue
        if (cx2 - cx1) * (cy2 - cy1) < AUG_MIN_VISIBLE * full:
            continue
        boxes.append((c, cx1, cy1, cx2, cy2))

    # --- Che 1 phần vật (cutout) ---
    for c, x1, y1, x2, y2 in boxes:
        if rng.random() >= AUG_CUTOUT_P:
            continue
        bw, bh = x2 - x1, y2 - y1
        cw, ch = bw * rng.uniform(0.2, 0.5), bh * rng.uniform(0.2, 0.5)
        ox, oy = x1 + rng.uniform(0, bw - cw), y1 + rng.uniform(0, bh - ch)
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.rectangle(out, (int(ox), int(oy)), (int(ox + cw), int(oy + ch)),
                      color, -1)

    # --- Màu: Hue / Saturation / Value ---
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-AUG_HUE, AUG_HUE)) % 180
    hsv[..., 1] *= rng.uniform(*AUG_SAT)
    hsv[..., 2] *= rng.uniform(*AUG_VAL)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8),
                       cv2.COLOR_HSV2BGR)

    # --- Nhoè / nhiễu ---
    if rng.random() < AUG_BLUR_P:
        if rng.random() < 0.5:
            k = int(rng.choice([3, 5]))
            out = cv2.GaussianBlur(out, (k, k), 0)
        else:   # nhoè chuyển động theo 1 hướng ngẫu nhiên
            k = int(rng.choice([5, 7, 9]))
            kern = np.zeros((k, k), np.float32)
            kern[k // 2, :] = 1.0 / k
            R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5),
                                        rng.uniform(0, 180), 1)
            kern = cv2.warpAffine(kern, R, (k, k))
            out = cv2.filter2D(out, -1, kern / max(kern.sum(), 1e-6))
    if rng.random() < AUG_NOISE_P:
        noise = rng.normal(0, rng.uniform(3, 10), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    new_labels = [
        (c, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
        for c, x1, y1, x2, y2 in boxes
    ]
    return out, new_labels


class Dataset:
    """Lưu ảnh + nhãn theo định dạng YOLO:
        dataset/images/xxx.jpg
        dataset/labels/xxx.txt   (class cx cy w h, chuẩn hoá 0..1)
        dataset/classes.txt      (mỗi dòng 1 tên lớp)
    """

    def __init__(self, root_dir):

        self.root_dir = root_dir
        self.images_dir = os.path.join(root_dir, "images")
        self.labels_dir = os.path.join(root_dir, "labels")
        self.classes_file = os.path.join(root_dir, "classes.txt")
        self.yaml_file = os.path.join(root_dir, "data.yaml")

        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

        self.classes = self._load_classes()

    def _load_classes(self):

        if not os.path.exists(self.classes_file):
            return []

        with open(self.classes_file, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def class_id(self, name):
        """Trả về id của lớp, tự thêm lớp mới nếu chưa có."""

        if name not in self.classes:
            self.classes.append(name)
            with open(self.classes_file, "w", encoding="utf-8") as f:
                f.write("\n".join(self.classes) + "\n")

        return self.classes.index(name)

    def _write(self, stem, img, labels):
        """Ghi ảnh + nhãn. labels: list (cls, cx, cy, bw, bh) chuẩn hoá."""

        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("Không mã hoá được ảnh")
        jpg.tofile(os.path.join(self.images_dir, stem + ".jpg"))

        lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                 for c, cx, cy, bw, bh in labels]
        with open(os.path.join(self.labels_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    def _read_labels(self, stem):
        path = os.path.join(self.labels_dir, stem + ".txt")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            rows = [r.split() for r in f if r.strip()]
        return [(int(r[0]), *map(float, r[1:5])) for r in rows]

    def save_sample(self, frame, boxes, n_aug=0):
        """boxes: list (class_name, x1, y1, x2, y2) theo pixel ảnh gốc.
        boxes rỗng = ảnh nền (giúp model bỏ qua các vật thể khác).
        n_aug: số ảnh augment sinh thêm từ mẫu này."""

        h, w = frame.shape[:2]
        stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"

        labels = []
        for name, x1, y1, x2, y2 in boxes:
            x1, x2 = sorted((max(0, x1), min(w, x2)))
            y1, y2 = sorted((max(0, y1), min(h, y2)))
            labels.append((self.class_id(name), (x1 + x2) / 2 / w,
                           (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))

        self._write(stem, frame, labels)
        self._augment(stem, frame, labels, n_aug)

    def _augment(self, stem, img, labels, n_aug):
        rng = np.random.default_rng()
        for k in range(1, n_aug + 1):
            a_img, a_lab = augment_sample(img, labels, rng)
            self._write(f"{stem}_aug{k}", a_img, a_lab)

    def _originals(self):
        """Đường dẫn ảnh gốc (không phải ảnh augment), đã sắp xếp."""
        return [
            p for p in sorted(glob.glob(os.path.join(self.images_dir, "*.jpg")))
            if not AUG_RE.search(os.path.splitext(os.path.basename(p))[0])
        ]

    def _aug_files(self):
        """{stem gốc: [đường dẫn ảnh augment]}."""
        out = {}
        for p in sorted(glob.glob(os.path.join(self.images_dir, "*_aug*.jpg"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            if AUG_RE.search(stem):
                out.setdefault(AUG_RE.sub("", stem), []).append(p)
        return out

    def regenerate_augment(self, n_aug, progress=None):
        """Xoá toàn bộ ảnh augment cũ rồi sinh lại n_aug ảnh / mẫu gốc.
        n_aug = 0 -> chỉ xoá. progress(i, tổng) gọi sau mỗi ảnh gốc.
        Trả về số ảnh augment đã tạo."""

        for paths in self._aug_files().values():
            for p in paths:
                stem = os.path.splitext(os.path.basename(p))[0]
                for f in (p, os.path.join(self.labels_dir, stem + ".txt")):
                    if os.path.exists(f):
                        os.remove(f)
        if n_aug <= 0:
            return 0

        originals = self._originals()
        made = 0
        for i, p in enumerate(originals, 1):
            stem = os.path.splitext(os.path.basename(p))[0]
            img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self._augment(stem, img, self._read_labels(stem), n_aug)
                made += n_aug
            if progress:
                progress(i, len(originals))
        return made

    def aug_count(self):
        return sum(len(v) for v in self._aug_files().values())

    def stats(self):
        """(tổng số ảnh gốc, số ảnh gốc có vật thể, số khung theo từng lớp).
        Không tính ảnh augment (xem aug_count)."""

        total = 0
        labeled = 0
        per_class = {name: 0 for name in self.classes}

        for img in self._originals():

            total += 1
            stem = os.path.splitext(os.path.basename(img))[0]
            label = os.path.join(self.labels_dir, stem + ".txt")

            if not os.path.exists(label):
                continue

            with open(label) as f:
                rows = [r.split() for r in f if r.strip()]

            if rows:
                labeled += 1

            for r in rows:
                idx = int(r[0])
                if idx < len(self.classes):
                    per_class[self.classes[idx]] += 1

        return total, labeled, per_class

    def write_split(self, val_ratio=0.3, seed=0):
        """Chia ảnh thành 2 cụm: train (70%) và val (30%), ghi ra
        train.txt / val.txt. Chia riêng ảnh có vật thể và ảnh nền để cả 2
        cụm đều có đủ 2 loại. seed cố định -> cùng dữ liệu thì cùng cách chia.
        Ảnh augment đi theo ảnh gốc của nó vào train; ảnh gốc ở val thì
        bản augment bị bỏ (val chỉ gồm ảnh gốc).
        Trả về (số ảnh train, số ảnh val)."""

        labeled, background = [], []

        for img in self._originals():
            stem = os.path.splitext(os.path.basename(img))[0]
            label = os.path.join(self.labels_dir, stem + ".txt")
            has_obj = (
                os.path.exists(label) and os.path.getsize(label) > 0
            )
            (labeled if has_obj else background).append(img)

        rng = random.Random(seed)
        train, val = [], []

        for group in (labeled, background):
            group = group[:]
            rng.shuffle(group)
            n_val = round(len(group) * val_ratio)
            # Còn >= 2 ảnh thì mỗi cụm phải có ít nhất 1 ảnh
            if len(group) >= 2:
                n_val = min(max(n_val, 1), len(group) - 1)
            val += group[:n_val]
            train += group[n_val:]

        augs = self._aug_files()
        train += [
            a for img in list(train)
            for a in augs.get(os.path.splitext(os.path.basename(img))[0], [])
        ]

        for name, files in (("train.txt", train), ("val.txt", val)):
            with open(os.path.join(self.root_dir, name), "w",
                      encoding="utf-8") as f:
                f.write("\n".join(p.replace("\\", "/") for p in files) + "\n")

        return len(train), len(val)

    def write_yaml(self):

        root = self.root_dir.replace("\\", "/")
        lines = [
            f"path: {json.dumps(root)}",
            "train: train.txt",   # 70% - dùng để train
            "val: val.txt",       # 30% - chỉ dùng để đánh giá mỗi epoch
            "names:",
        ]
        for i, name in enumerate(self.classes):
            lines.append(f"  {i}: {json.dumps(name, ensure_ascii=False)}")

        with open(self.yaml_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        return self.yaml_file


class LabelDialog(tk.Toplevel):
    """Hộp thoại vẽ khung quanh vật thể trên ảnh vừa chụp."""

    MAX_SIZE = (960, 720)
    COLORS = ["#00e676", "#ff9100", "#2979ff", "#ff1744", "#d500f9", "#ffea00"]

    def __init__(self, parent, frame, classes, default_class, on_save):

        super().__init__(parent)
        self.title("Gán nhãn vật thể")
        self.transient(parent)
        self.resizable(False, False)

        self.frame = frame
        self.on_save = on_save
        self.classes = list(classes)

        self.boxes = []      # (class_name, x1, y1, x2, y2) toạ độ canvas
        self.items = []      # id hình vẽ trên canvas cho từng box
        self.drag_start = None
        self.drag_rect = None

        # --- Thanh chọn lớp ---
        top = tk.Frame(self, padx=8, pady=6)
        top.pack(fill=tk.X)

        tk.Label(top, text="Tên vật thể:").pack(side=tk.LEFT)
        self.class_var = tk.StringVar(value=default_class)
        ttk.Combobox(
            top,
            textvariable=self.class_var,
            values=self.classes,
            width=24
        ).pack(side=tk.LEFT, padx=6)

        tk.Label(
            top,
            text="Kéo chuột để vẽ khung. Lưu không có khung = ảnh nền.",
            fg="#555"
        ).pack(side=tk.LEFT, padx=8)

        # --- Ảnh ---
        self.photo, self.scale = frame_to_photo(frame, *self.MAX_SIZE)

        self.canvas = tk.Canvas(
            self,
            width=self.photo.width(),
            height=self.photo.height(),
            cursor="crosshair",
            highlightthickness=0
        )
        self.canvas.pack(padx=8)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        # --- Nút ---
        bottom = tk.Frame(self, padx=8, pady=8)
        bottom.pack(fill=tk.X)

        self.info_var = tk.StringVar(value="0 khung")
        tk.Label(bottom, textvariable=self.info_var).pack(side=tk.LEFT)

        tk.Button(
            bottom, text="Huỷ (Esc)", width=12, command=self.destroy
        ).pack(side=tk.RIGHT, padx=4)

        tk.Button(
            bottom, text="Lưu (Enter)", width=12,
            bg="#4caf50", fg="white", command=self._save
        ).pack(side=tk.RIGHT, padx=4)

        tk.Button(
            bottom, text="Xoá khung cuối (Ctrl+Z)", command=self._undo
        ).pack(side=tk.RIGHT, padx=4)

        self.bind("<Return>", lambda e: self._save())
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Control-z>", lambda e: self._undo())

        self.grab_set()
        self.focus_set()

    def _color(self, name):

        idx = self.classes.index(name) if name in self.classes else len(self.classes)
        return self.COLORS[idx % len(self.COLORS)]

    def _clamp(self, x, y):

        return (
            min(max(x, 0), self.photo.width()),
            min(max(y, 0), self.photo.height())
        )

    def _on_press(self, event):

        self.drag_start = self._clamp(event.x, event.y)
        self.drag_rect = self.canvas.create_rectangle(
            *self.drag_start, *self.drag_start,
            outline="yellow", width=2, dash=(4, 2)
        )

    def _on_drag(self, event):

        if self.drag_rect:
            x, y = self._clamp(event.x, event.y)
            self.canvas.coords(self.drag_rect, *self.drag_start, x, y)

    def _on_release(self, event):

        if not self.drag_rect:
            return

        self.canvas.delete(self.drag_rect)
        self.drag_rect = None

        x1, y1 = self.drag_start
        x2, y2 = self._clamp(event.x, event.y)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        if x2 - x1 < 5 or y2 - y1 < 5:
            return

        name = self.class_var.get().strip()
        if not name:
            messagebox.showwarning(
                "Thiếu tên", "Nhập tên vật thể trước khi vẽ khung.", parent=self
            )
            return

        if name not in self.classes:
            self.classes.append(name)

        color = self._color(name)
        rect = self.canvas.create_rectangle(
            x1, y1, x2, y2, outline=color, width=2
        )
        text = self.canvas.create_text(
            x1 + 3, y1 + 2, text=name, anchor="nw",
            fill=color, font=("Segoe UI", 10, "bold")
        )

        self.boxes.append((name, x1, y1, x2, y2))
        self.items.append((rect, text))
        self.info_var.set(f"{len(self.boxes)} khung")

    def _undo(self):

        if not self.boxes:
            return

        self.boxes.pop()
        for item in self.items.pop():
            self.canvas.delete(item)
        self.info_var.set(f"{len(self.boxes)} khung")

    def _save(self):

        s = self.scale
        boxes = [
            (name, x1 / s, y1 / s, x2 / s, y2 / s)
            for name, x1, y1, x2, y2 in self.boxes
        ]

        try:
            self.on_save(self.frame, boxes, self.class_var.get().strip())
        except Exception as e:
            messagebox.showerror("Lỗi lưu ảnh", str(e), parent=self)
            return

        self.destroy()


def results_csv_path():
    """ultralytics ghi kết quả từng epoch (loss train/val, mAP...) vào đây."""
    return os.path.join(RUNS_DIR, "custom", "results.csv")


def read_results_csv(path):
    """Đọc results.csv -> {tên cột: [giá trị theo epoch]}. Lỗi/chưa có -> {}."""

    try:
        with open(path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except OSError:
        return {}

    if len(rows) < 2:
        return {}

    header = [h.strip() for h in rows[0]]
    data = {h: [] for h in header}

    for row in rows[1:]:
        if len(row) != len(header):
            continue  # dòng đang ghi dở
        try:
            values = [float(v) for v in row]
        except ValueError:
            continue
        for h, v in zip(header, values):
            data[h].append(v)

    return data


class TrainingChart(tk.Toplevel):
    """Biểu đồ hội tụ: loss train vs val, mAP, precision/recall theo epoch.
    Tự đọc lại results.csv mỗi giây khi đang train."""

    # Bảng màu đã kiểm tra (phân biệt được với người mù màu); val thêm nét
    # đứt + nhãn chữ nên không phụ thuộc vào màu.
    C1 = "#257de0"   # xanh dương
    C2 = "#f47230"   # cam
    INK = "#191919"
    INK_2 = "#666666"
    GRID = "#e5e5e5"

    LOSS_PARTS = ("box_loss", "cls_loss", "dfl_loss")

    def __init__(self, parent, csv_path):

        super().__init__(parent)
        self.title("Biểu đồ train - kiểm tra độ hội tụ")
        self.geometry("1150x620")

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        self.csv_path = csv_path
        self.last_mtime = None
        self.data = {}
        self.series = []   # (ax, label, xs, ys) cho phần hiện số khi rê chuột

        self.summary_var = tk.StringVar(value="Đang chờ epoch đầu tiên...")
        tk.Label(
            self, textvariable=self.summary_var, anchor="w", justify=tk.LEFT,
            font=("Segoe UI", 10), padx=10, pady=6
        ).pack(fill=tk.X)

        self.fig = Figure(figsize=(11.5, 5.2), dpi=100, facecolor="white")
        self.axes = self.fig.subplots(1, 3)
        self.fig.subplots_adjust(
            left=0.06, right=0.94, top=0.86, bottom=0.12, wspace=0.32
        )

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.hover_var = tk.StringVar(
            value="Rê chuột lên biểu đồ để xem giá trị từng epoch"
        )
        tk.Label(
            self, textvariable=self.hover_var, anchor="w", fg=self.INK_2,
            padx=10, pady=4
        ).pack(fill=tk.X)

        self.vlines = []
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)

        self._draw_empty()
        self._poll()

    # ---------- Vẽ ----------

    def _style(self, ax, title, ylabel):

        ax.set_title(title, loc="left", fontsize=11, color=self.INK, pad=24)
        ax.set_xlabel("Epoch", color=self.INK_2, fontsize=9)
        ax.set_ylabel(ylabel, color=self.INK_2, fontsize=9)
        ax.tick_params(colors=self.INK_2, labelsize=8, length=0)
        ax.grid(True, color=self.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(self.GRID)

    def _draw_empty(self):

        titles = [
            ("Loss (box + cls + dfl)", "Loss"),
            ("mAP trên tập val", "mAP"),
            ("Precision / Recall trên tập val", "Giá trị"),
        ]
        for ax, (t, y) in zip(self.axes, titles):
            ax.clear()
            self._style(ax, t, y)
        self.canvas.draw_idle()

    def _line(self, ax, xs, ys, color, label, dashed=False):

        ax.plot(
            xs, ys, color=color, linewidth=2,
            linestyle=(0, (5, 3)) if dashed else "-",
            label=label, solid_capstyle="round"
        )
        self.series.append((ax, label, xs, ys))

    def _end_labels(self, ax):
        """Nhãn trực tiếp ở cuối mỗi đường (chữ màu mực, không dùng màu
        series). Đẩy các nhãn cách nhau tối thiểu 12 px để không chồng chữ.
        Gọi sau khi đã đặt giới hạn trục."""

        ax.get_ylim()  # buộc tự co giãn trục trước khi đổi toạ độ

        items = []
        for a, label, xs, ys in self.series:
            if a is ax:
                py = ax.transData.transform((xs[-1], ys[-1]))[1]
                items.append([py, py, label, xs[-1], ys[-1]])

        items.sort(key=lambda it: it[0])
        gap = 12
        for i in range(1, len(items)):
            items[i][1] = max(items[i][1], items[i - 1][1] + gap)

        px_to_pt = 72 / self.fig.dpi
        for py, new_py, label, x, y in items:
            ax.annotate(
                label, (x, y),
                xytext=(6, (new_py - py) * px_to_pt),
                textcoords="offset points", va="center",
                fontsize=8, color=self.INK_2, annotation_clip=False
            )

    def _total(self, prefix):

        parts = [self.data.get(f"{prefix}/{p}") for p in self.LOSS_PARTS]
        if any(p is None or not p for p in parts):
            return None
        return [sum(v) for v in zip(*parts)]

    def _redraw(self):

        d = self.data
        xs = [int(e) for e in d.get("epoch", [])]
        if not xs:
            return

        self.series = []
        self.vlines = []
        ax_loss, ax_map, ax_pr = self.axes
        for ax in self.axes:
            ax.clear()

        self._style(ax_loss, "Loss (box + cls + dfl)", "Loss")
        self._style(ax_map, "mAP trên tập val", "mAP")
        self._style(ax_pr, "Precision / Recall trên tập val", "Giá trị")

        train_loss = self._total("train")
        val_loss = self._total("val")
        if train_loss:
            self._line(ax_loss, xs, train_loss, self.C1, "train (70%)")
        if val_loss:
            self._line(ax_loss, xs, val_loss, self.C2, "val (30%)", dashed=True)
        # Thang log: các đợt tăng vọt đầu train không ép phẳng phần cuối,
        # nơi cần nhìn rõ để đánh giá hội tụ
        if train_loss or val_loss:
            from matplotlib.ticker import FuncFormatter, LogLocator
            ax_loss.set_yscale("log")
            # Số thường (2, 5, 10, 20...) thay cho dạng 2×10^0
            fmt = FuncFormatter(lambda v, _: f"{v:g}")
            ax_loss.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax_loss.yaxis.set_major_formatter(fmt)
            ax_loss.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax_loss.set_ylabel("Loss (thang log)", color=self.INK_2, fontsize=9)

        for ax, keys in (
            (ax_map, (("metrics/mAP50(B)", "mAP50", self.C1, False),
                      ("metrics/mAP50-95(B)", "mAP50-95", self.C2, True))),
            (ax_pr, (("metrics/precision(B)", "Precision", self.C1, False),
                     ("metrics/recall(B)", "Recall", self.C2, True))),
        ):
            for key, label, color, dashed in keys:
                if d.get(key):
                    self._line(ax, xs, d[key], color, label, dashed)
            ax.set_ylim(0, 1.05)

        # Epoch tốt nhất (mAP50-95 cao nhất) - model best.pt lấy ở epoch này
        best_ep = None
        m = d.get("metrics/mAP50-95(B)")
        if m:
            i = max(range(len(m)), key=lambda k: m[k])
            best_ep = xs[i]
            ax_map.plot(
                [best_ep], [m[i]], "o", markersize=8, color=self.C2,
                markeredgecolor="white", markeredgewidth=2, zorder=5
            )
            ax_map.annotate(
                f"tốt nhất: epoch {best_ep}", (best_ep, m[i]),
                xytext=(0, -18), textcoords="offset points", ha="center",
                fontsize=8, color=self.INK, zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none")
            )

        for ax in self.axes:
            ax.set_xlim(xs[0] - 0.5, xs[-1] + max(1.5, len(xs) * 0.2))
            # Chú thích nằm ngay dưới tiêu đề, ngoài vùng vẽ -> không đè đường
            ax.legend(
                loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
                frameon=False, fontsize=8, labelcolor=self.INK_2,
                handlelength=2.5, borderaxespad=0.2
            )
            self._end_labels(ax)
            self.vlines.append(
                ax.axvline(xs[0], color=self.INK_2, linewidth=0.8,
                           visible=False)
            )

        self.summary_var.set(
            self._verdict(xs, train_loss, val_loss, best_ep)
        )
        self.canvas.draw_idle()

    def _verdict(self, xs, train_loss, val_loss, best_ep):
        """Nhận xét nhanh về độ hội tụ từ xu hướng các epoch gần nhất."""

        head = f"Epoch {xs[-1]}"
        if best_ep is not None:
            m = self.data["metrics/mAP50-95(B)"]
            head += (f"  |  mAP50 = {self.data['metrics/mAP50(B)'][-1]:.3f}, "
                     f"mAP50-95 = {m[-1]:.3f}  |  tốt nhất ở epoch {best_ep}")

        if not (train_loss and val_loss) or len(xs) < 6:
            return head + "\nCần thêm vài epoch để đánh giá xu hướng."

        k = max(3, len(xs) // 5)   # so sánh k epoch gần nhất với k epoch trước

        def trend(v):
            prev = sum(v[-2 * k:-k]) / k
            last = sum(v[-k:]) / k
            return (last - prev) / max(prev, 1e-9)

        t_tr, t_val = trend(train_loss), trend(val_loss)

        if t_tr < -0.02 and t_val > 0.02:
            note = ("⚠ Loss train vẫn giảm nhưng loss val tăng lại -> có dấu "
                    "hiệu OVERFITTING (học thuộc). Thêm ảnh hoặc giảm epoch; "
                    f"model tốt nhất (epoch {best_ep}) vẫn được giữ.")
        elif abs(t_tr) <= 0.02 and abs(t_val) <= 0.02:
            note = ("✓ Loss train và val đều đã đi ngang -> model đã HỘI TỤ, "
                    "train thêm epoch ít có lợi.")
        elif t_tr < 0 and t_val < 0:
            note = ("… Loss train và val đều còn giảm -> CHƯA hội tụ hẳn, "
                    "có thể tăng số epoch.")
        else:
            note = "… Loss đang dao động, theo dõi thêm vài epoch."

        return head + "\n" + note

    # ---------- Tương tác ----------

    def _on_hover(self, event):

        if event.inaxes is None or event.xdata is None or not self.series:
            return

        ep = round(event.xdata)
        parts = []
        for ax, label, xs, ys in self.series:
            if ax is event.inaxes and ep in xs:
                parts.append(f"{label}: {ys[xs.index(ep)]:.4f}")

        if not parts:
            return

        for line in self.vlines:
            line.set_xdata([ep, ep])
            line.set_visible(True)
        self.hover_var.set(f"Epoch {ep}  —  " + "   ".join(parts))
        self.canvas.draw_idle()

    # ---------- Cập nhật ----------

    def _poll(self):

        if not self.winfo_exists():
            return

        try:
            mtime = os.path.getmtime(self.csv_path)
        except OSError:
            mtime = None

        if mtime and mtime != self.last_mtime:
            data = read_results_csv(self.csv_path)
            if data.get("epoch"):
                self.last_mtime = mtime
                self.data = data
                self._redraw()

        self.after(1000, self._poll)


TRAIN_SCRIPT = r"""
import sys
import torch
from ultralytics import YOLO

data, base, project, epochs, imgsz = sys.argv[1:6]

# Có GPU (CUDA) thì train bằng GPU, batch lớn hơn cho nhanh; không thì CPU.
if torch.cuda.is_available():
    device, batch = 0, 16
    print("DEVICE: GPU " + torch.cuda.get_device_name(0), flush=True)
else:
    device, batch = "cpu", 8
    print("DEVICE: CPU", flush=True)

model = YOLO(base)
model.train(
    data=data,
    epochs=int(epochs),
    imgsz=int(imgsz),
    batch=batch,
    device=device,
    workers=0,
    project=project,
    name="custom",
    exist_ok=True,
    plots=False,
)
"""


class Trainer:
    """Chạy train YOLO trong tiến trình con để GUI không bị treo."""

    # Dòng tiến độ có thể bắt đầu bằng mã ANSI (\x1b[K)
    EPOCH_RE = re.compile(r"^(?:\x1b\[[0-9;]*[A-Za-z])*\s*(\d+)/(\d+)\s")

    def __init__(self, data_yaml, epochs, imgsz=640):

        self.data_yaml = data_yaml
        self.epochs = epochs
        self.imgsz = imgsz

        self.proc = None
        self.status = "Starting..."
        self.device = "?"
        self.done = False
        self.success = False
        self.best_path = None
        self.log_path = os.path.join(RUNS_DIR, "train_log.txt")

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):

        os.makedirs(RUNS_DIR, exist_ok=True)
        save_dir = os.path.join(RUNS_DIR, "custom")

        # Xoá kết quả lần trước. results.csv bị ultralytics ghi NỐI TIẾP
        # nên không xoá thì biểu đồ sẽ lẫn dữ liệu cũ.
        for old in (
            os.path.join(save_dir, "weights", "best.pt"),
            results_csv_path(),
        ):
            if os.path.exists(old):
                os.remove(old)

        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")

        try:
            self.proc = subprocess.Popen(
                [
                    sys.executable, "-c", TRAIN_SCRIPT,
                    self.data_yaml, BASE_MODEL, RUNS_DIR,
                    str(self.epochs), str(self.imgsz),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

            with open(self.log_path, "w", encoding="utf-8") as log:
                # text=True: '\r' của thanh tiến trình cũng tách thành dòng
                for line in self.proc.stdout:
                    log.write(line)
                    if line.startswith("DEVICE: "):
                        self.device = line[8:].strip()
                        self.status = f"Starting... ({self.device})"
                        continue
                    m = self.EPOCH_RE.match(line)
                    if m:
                        self.status = (f"Training epoch {m.group(1)}/{m.group(2)}"
                                       f" ({self.device})")

            code = self.proc.wait()

        except Exception as e:
            self.status = f"Lỗi train: {e}"
            self.done = True
            return

        # Tìm best.pt (đề phòng ultralytics đổi thư mục lưu)
        candidates = glob.glob(
            os.path.join(RUNS_DIR, "**", "weights", "best.pt"),
            recursive=True
        )

        if code == 0 and candidates:
            self.best_path = max(candidates, key=os.path.getmtime)
            self.success = True
            self.status = "Train xong"
        elif code != 0 and self.status != "Đã dừng":
            self.status = f"Train lỗi (xem {self.log_path})"

        self.done = True

    def cancel(self):

        if self.proc and self.proc.poll() is None:
            self.status = "Đã dừng"
            self.proc.terminate()


class CameraApp:

    # Kiểm tra frame mới mỗi 10 ms (rất nhẹ); chỉ giải mã + vẽ khi có frame
    # mới. Kiểm tra thưa (33 ms) sẽ lệch nhịp với camera 30 FPS và bỏ sót frame.
    UPDATE_INTERVAL_MS = 10
    DISPLAY_SIZE = (800, 600)

    def __init__(self, root, default_url):

        self.root = root
        self.root.title("Phone Industrial Camera")

        self.camera = None
        self.detector = None
        self.trainer = None
        self.chart = None
        self.split_info = ""
        self.dataset = Dataset(DATASET_DIR)
        self.last_class = self.dataset.classes[-1] if self.dataset.classes else ""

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

        # --- Hàng 2: chụp mẫu + train ---
        train_bar = tk.Frame(root, padx=8)
        train_bar.pack(fill=tk.X)

        self.capture_btn = tk.Button(
            train_bar,
            text="📷 Chụp mẫu",
            width=14,
            bg="#2196f3",
            fg="white",
            state=tk.DISABLED,
            command=self.capture
        )
        self.capture_btn.pack(side=tk.LEFT)

        # Augmentation: mỗi mẫu chụp sinh thêm N ảnh biến đổi (chỉ vào train)
        self.aug_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            train_bar, text="Augment x", variable=self.aug_var
        ).pack(side=tk.LEFT, padx=(8, 0))
        self.aug_n_var = tk.IntVar(value=3)
        tk.Spinbox(
            train_bar, from_=1, to=10, width=3, textvariable=self.aug_n_var
        ).pack(side=tk.LEFT)
        tk.Button(
            train_bar,
            text="Tạo lại augment",
            command=self.regenerate_augment
        ).pack(side=tk.LEFT, padx=(6, 0))

        tk.Label(train_bar, text="Epochs:").pack(side=tk.LEFT, padx=(12, 4))
        self.epochs_var = tk.IntVar(value=50)
        tk.Spinbox(
            train_bar,
            from_=5,
            to=500,
            increment=5,
            width=5,
            textvariable=self.epochs_var
        ).pack(side=tk.LEFT)

        self.train_btn = tk.Button(
            train_bar,
            text="Train",
            width=12,
            bg="#ff9800",
            fg="white",
            command=self.toggle_train
        )
        self.train_btn.pack(side=tk.LEFT, padx=8)

        tk.Button(
            train_bar,
            text="Biểu đồ train",
            command=self.show_chart
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            train_bar,
            text="Mở thư mục dataset",
            command=lambda: os.startfile(DATASET_DIR)
        ).pack(side=tk.LEFT)

        self.dataset_var = tk.StringVar()
        tk.Label(
            train_bar,
            textvariable=self.dataset_var,
            anchor="w"
        ).pack(side=tk.LEFT, padx=12, fill=tk.X, expand=True)

        # --- Hàng 3: nhận diện ---
        det_bar = tk.Frame(root, padx=8, pady=4)
        det_bar.pack(fill=tk.X)

        self.detect_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            det_bar,
            text="Nhận diện vật thể đã train",
            variable=self.detect_var,
            command=self._on_toggle_detect
        ).pack(side=tk.LEFT)

        tk.Label(det_bar, text="Confidence:").pack(side=tk.LEFT, padx=(12, 4))
        self.conf_var = tk.DoubleVar(value=0.5)
        tk.Scale(
            det_bar,
            from_=0.1,
            to=0.9,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            length=150,
            variable=self.conf_var,
            command=self._on_conf_change
        ).pack(side=tk.LEFT)

        self.smooth_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            det_bar,
            text="Làm mướt toạ độ (Kalman + EMA)",
            variable=self.smooth_var,
            command=self._on_toggle_smooth
        ).pack(side=tk.LEFT, padx=(12, 0))

        self.detect_info_var = tk.StringVar(value="")
        tk.Label(
            det_bar,
            textvariable=self.detect_info_var,
            anchor="w",
            justify=tk.LEFT
        ).pack(side=tk.LEFT, padx=12, fill=tk.X, expand=True)

        # --- Hàng 3b: các vùng ---
        zone_bar = tk.Frame(root, padx=8)
        zone_bar.pack(fill=tk.X, pady=(0, 4))

        self.roi_btn = tk.Button(
            zone_bar,
            text="Vẽ ROI",
            width=10,
            command=self.begin_roi
        )
        self.roi_btn.pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            zone_bar,
            text="Xoá ROI",
            width=10,
            command=self.clear_roi
        ).pack(side=tk.LEFT)

        # In_Zone: ngoài vùng này tô đen + chỉ nhận diện trong vùng này
        self.in_btn = tk.Button(
            zone_bar,
            text="Vẽ In_Zone",
            width=10,
            command=lambda: self.begin_roi("in")
        )
        self.in_btn.pack(side=tk.LEFT, padx=(12, 4))

        tk.Button(
            zone_bar,
            text="Xoá In_Zone",
            width=10,
            command=lambda: self.set_zone("in", None)
        ).pack(side=tk.LEFT)

        # Out_Zone: bên trong vùng này tô đen
        self.out_btn = tk.Button(
            zone_bar,
            text="Vẽ Out_Zone",
            width=11,
            command=lambda: self.begin_roi("out")
        )
        self.out_btn.pack(side=tk.LEFT, padx=(12, 4))

        tk.Button(
            zone_bar,
            text="Xoá Out_Zone",
            width=11,
            command=lambda: self.set_zone("out", None)
        ).pack(side=tk.LEFT)

        # Package_Zone: vật vào vùng này vẽ màu xanh dương
        self.pkg_btn = tk.Button(
            zone_bar,
            text="Vẽ Package_Zone",
            width=15,
            command=lambda: self.begin_roi("pkg")
        )
        self.pkg_btn.pack(side=tk.LEFT, padx=(12, 4))

        tk.Button(
            zone_bar,
            text="Xoá Package_Zone",
            width=15,
            command=lambda: self.set_zone("pkg", None)
        ).pack(side=tk.LEFT)

        self.roi_mask_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            zone_bar,
            text="Tô đen (ngoài In_Zone, trong Out_Zone)",
            variable=self.roi_mask_var,
            command=self._on_toggle_roi_mask
        ).pack(side=tk.LEFT, padx=(8, 0))

        # --- Hàng 4: bám theo màu (threshold) ---
        color_bar = tk.Frame(root, padx=8, pady=(0))
        color_bar.pack(fill=tk.X, pady=(0, 4))

        self.color_track_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            color_bar,
            text="Bám theo màu khi YOLO mất vật (threshold HSV)",
            variable=self.color_track_var,
            command=self._on_toggle_color
        ).pack(side=tk.LEFT)

        self.show_mask_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            color_bar,
            text="Hiện vùng threshold",
            variable=self.show_mask_var
        ).pack(side=tk.LEFT, padx=(12, 0))

        # Xem cả khung hình sau threshold (trắng = lọt ngưỡng)
        self.thresh_view = False
        self.thresh_btn = tk.Button(
            color_bar,
            text="Xem ảnh threshold",
            width=18,
            command=self.toggle_threshold_view
        )
        self.thresh_btn.pack(side=tk.LEFT, padx=(12, 0))

        self.refine_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            color_bar,
            text="Bám bằng threshold sau khi detect",
            variable=self.refine_var,
            command=self._on_toggle_skin
        ).pack(side=tk.LEFT, padx=(12, 0))

        self.skin_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            color_bar,
            text="Tay → nền",
            variable=self.skin_var,
            command=self._on_toggle_skin
        ).pack(side=tk.LEFT, padx=(12, 0))

        self.shadow_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            color_bar,
            text="Bỏ bóng",
            variable=self.shadow_var,
            command=self._on_toggle_skin
        ).pack(side=tk.LEFT, padx=(6, 0))

        # Ảnh nền (bàn trống) để thay tay / bóng bằng nền
        self.bg_model = BackgroundModel()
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

        # --- Khung hiển thị video + nhật ký gắp/thả bên phải ---
        body = tk.Frame(root)
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        w, h = self.DISPLAY_SIZE
        video_frame = tk.Frame(body, bg="black", width=w, height=h)
        video_frame.pack(side=tk.LEFT)
        video_frame.pack_propagate(False)

        self.video_label = tk.Label(video_frame, bg="black")
        self.video_label.pack(expand=True)

        log_frame = tk.Frame(body, padx=8)
        log_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(
            log_frame, text="Nhật ký gắp / thả", font=("Segoe UI", 10, "bold"),
            anchor="w"
        ).pack(fill=tk.X)

        self.held_var = tk.StringVar(value="Đang gắp: -")
        tk.Label(
            log_frame, textvariable=self.held_var, anchor="w", fg="#b36b00",
            justify=tk.LEFT, wraplength=300
        ).pack(fill=tk.X, pady=(2, 4))

        list_wrap = tk.Frame(log_frame)
        list_wrap.pack(fill=tk.BOTH, expand=True)
        scroll = tk.Scrollbar(list_wrap)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.event_list = tk.Listbox(
            list_wrap, width=42, font=("Consolas", 9),
            yscrollcommand=scroll.set, activestyle="none"
        )
        self.event_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.config(command=self.event_list.yview)

        tk.Button(
            log_frame, text="Mở file events.csv",
            command=lambda: os.path.exists(EVENTS_CSV) and os.startfile(EVENTS_CSV)
        ).pack(fill=tk.X, pady=(4, 0))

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

        # --- ROI ---
        self.roi = load_roi()      # (x1, y1, x2, y2) chuẩn hoá 0..1
        self.in_zone = load_roi(IN_ZONE_FILE)     # cùng định dạng ROI
        self.out_zone = load_roi(OUT_ZONE_FILE)
        self.pkg_zone = load_roi(PACKAGE_ZONE_FILE)
        self.draw_target = "roi"   # đang vẽ "roi" / "in" / "out" / "pkg"
        self.roi_drawing = False
        self.roi_drag = None       # (x0, y0, x1, y1) toạ độ trên khung hiển thị

        self.video_label.bind("<ButtonPress-1>", self._roi_press)
        self.video_label.bind("<B1-Motion>", self._roi_motion)
        self.video_label.bind("<ButtonRelease-1>", self._roi_release)
        root.bind("<Escape>", lambda e: self._end_roi_mode())

        self._refresh_dataset_info()

        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._update_frame()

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

        if self.detector:
            self.detector.clear()
        self.detect_info_var.set("")
        self.held_var.set("Đang gắp: -")

    # ---------- Chụp mẫu ----------

    def capture(self):

        frame = self.camera.get_frame() if self.camera else None

        if frame is None:
            messagebox.showwarning("Chụp mẫu", "Chưa có hình từ camera.")
            return

        LabelDialog(
            self.root,
            frame,
            self.dataset.classes,
            self.last_class,
            self._save_sample
        )

    def _save_sample(self, frame, boxes, current_class):

        self.dataset.save_sample(frame, boxes, self._aug_n())
        if current_class:
            self.last_class = current_class
        self._refresh_dataset_info()

    def _aug_n(self):
        """Số ảnh augment / mẫu theo GUI (0 nếu tắt)."""
        if not self.aug_var.get():
            return 0
        try:
            return max(0, min(10, int(self.aug_n_var.get())))
        except (tk.TclError, ValueError):
            return 3

    def regenerate_augment(self):

        if self.trainer and not self.trainer.done:
            messagebox.showinfo("Augment", "Đang train, đợi train xong.")
            return
        n = self._aug_n()
        total, _, _ = self.dataset.stats()
        msg = (f"Xoá {self.dataset.aug_count()} ảnh augment cũ và tạo lại "
               f"{n} ảnh / mẫu cho {total} mẫu gốc?" if n else
               f"Augment đang tắt: xoá {self.dataset.aug_count()} ảnh "
               "augment cũ?")
        if not messagebox.askyesno("Augment", msg):
            return

        def progress(i, total):
            self.dataset_var.set(f"Đang augment {i}/{total}...")
            self.root.update_idletasks()

        self.root.config(cursor="watch")
        try:
            self.dataset.regenerate_augment(n, progress)
        finally:
            self.root.config(cursor="")
        self._refresh_dataset_info()

    def _refresh_dataset_info(self):

        total, labeled, per_class = self.dataset.stats()
        parts = [f"{name}: {n}" for name, n in per_class.items()]
        detail = (" | " + ", ".join(parts)) if parts else ""
        n_aug = self.dataset.aug_count()
        aug = f", +{n_aug} ảnh augment" if n_aug else ""
        self.dataset_var.set(
            f"Dataset: {total} ảnh gốc ({labeled} có vật thể, "
            f"{total - labeled} ảnh nền{aug}){detail}"
        )

    # ---------- Train ----------

    def toggle_train(self):

        if self.trainer and not self.trainer.done:
            self.trainer.cancel()
            return

        total, labeled, _ = self.dataset.stats()

        if labeled < 2:
            messagebox.showinfo(
                "Train",
                "Cần ít nhất 2 ảnh có vẽ khung vật thể "
                "(1 cho train, 1 cho validate).\n"
                "Bấm 'Chụp mẫu' và kéo chuột vẽ khung quanh vật thể trước."
            )
            return

        if labeled < 20 and not messagebox.askyesno(
            "Train",
            f"Mới có {labeled} ảnh có vật thể (nên có từ 20-50 ảnh, "
            "nhiều góc độ/ánh sáng/khoảng cách).\nVẫn train?"
        ):
            return

        try:
            epochs = int(self.epochs_var.get())
        except (tk.TclError, ValueError):
            epochs = 50

        # Chia 70% train / 30% validate
        n_train, n_val = self.dataset.write_split(val_ratio=0.3)

        self.trainer = Trainer(self.dataset.write_yaml(), epochs)
        self.train_btn.config(text="Dừng train", bg="#9e9e9e")
        self.split_info = f"train {n_train} ảnh / val {n_val} ảnh"

        self.show_chart()

    def show_chart(self):

        if self.chart and self.chart.winfo_exists():
            self.chart.lift()
            return

        if not self.trainer and not os.path.exists(results_csv_path()):
            messagebox.showinfo("Biểu đồ", "Chưa có kết quả train nào.")
            return

        self.chart = TrainingChart(self.root, results_csv_path())

    def _poll_trainer(self):

        t = self.trainer
        if not t:
            return

        if not t.done:
            self.status_var.set(f"{t.status}  ({self.split_info})")
            return

        # Train vừa kết thúc
        self.trainer = None
        self.train_btn.config(text="Train", bg="#ff9800")

        if t.success:
            shutil.copy2(t.best_path, CUSTOM_MODEL)
            self._reload_detector()
            messagebox.showinfo(
                "Train",
                "Train xong! Đã bật nhận diện bằng model mới.\n"
                f"Model: {CUSTOM_MODEL}"
            )
        else:
            messagebox.showwarning("Train", t.status)

        self.status_var.set(
            "Running" if self.camera else "Stopped"
        )

    # ---------- Nhận diện ----------

    def _reload_detector(self):

        if self.detector:
            self.detector.stop()
            self.detector = None

        self.detect_var.set(True)
        self._on_toggle_detect()

    def _on_toggle_detect(self):

        if self.detect_var.get():

            if not os.path.exists(CUSTOM_MODEL):
                self.detect_var.set(False)
                messagebox.showinfo(
                    "Nhận diện",
                    "Chưa có model đã train.\n"
                    "Hãy 'Chụp mẫu' vật thể rồi bấm 'Train' trước."
                )
                return

            if self.detector is None:
                self.detector = ObjectDetector(CUSTOM_MODEL)
                self.detector.conf = self.conf_var.get()
                self.detector.set_color_tracking(self.color_track_var.get())
                self.detector.set_smoothing(self.smooth_var.get())
                self.detector.set_skin_filter(self.skin_var.get())
                self.detector.set_shadow_filter(self.shadow_var.get())
                self.detector.set_refine(self.refine_var.get())
                self.detector.set_threshold_tracking(self.refine_var.get())
                self.detector.set_bg_model(self.bg_model)
        else:
            if self.detector:
                self.detector.clear()
            self.detect_info_var.set("")
            self.held_var.set("Đang gắp: -")

    def _on_conf_change(self, _value):

        if self.detector:
            self.detector.conf = self.conf_var.get()

    # ---------- Vòng cập nhật ----------

    def _update_frame(self):

        t_start = time.perf_counter()

        self._poll_trainer()

        cam = self.camera

        # Chỉ giải mã + vẽ khi camera có frame mới
        if cam and cam.received_frames != self.last_frame_id:

            self.last_frame_id = cam.received_frames

            t0 = time.perf_counter()
            frame = cam.get_frame(self.decode_reduce)

            if frame is not None:

                self._choose_decode_reduce(frame)

                h, w = frame.shape[:2]
                in_px = roi_to_pixels(self.in_zone, w, h)
                out_px = roi_to_pixels(self.out_zone, w, h)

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
                        "khi threshold")

                # Lọc theo vùng luôn áp dụng, kể cả khi không tô đen
                if self.detect_var.get() and self.detector:
                    self.detector.submit(frame, in_px, out_px)

                self._render()
                self.proc_ms = (time.perf_counter() - t0) * 1000
                self._update_fps()

        if self.detector:
            for ev in self.detector.pop_events():
                self._log_event(ev)

        # Trừ thời gian đã xử lý để giữ đúng nhịp
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        delay = max(1, self.UPDATE_INTERVAL_MS - elapsed_ms)
        self.root.after(delay, self._update_frame)

    EVENT_TEXT = {
        "pick": "GẮP LÊN",
        "drop": "THẢ XUỐNG",
        "left": "RA KHỎI KHUNG",
        "timeout": "GẮP QUÁ LÂU - BỎ THEO DÕI",
    }

    def _log_event(self, ev):
        """Hiện sự kiện gắp/thả lên danh sách và ghi vào events.csv."""

        w, h = ev["size"]
        roi_px = roi_to_pixels(self.roi, w, h)

        def where(box):
            if roi_px is None or box is None:
                return ""
            return "trong ROI" if box_in_roi(box, roi_px) else "ngoài ROI"

        def center(box):
            return ((box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h)

        t = time.strftime("%H:%M:%S", time.localtime(ev["time"]))
        kind = self.EVENT_TEXT.get(ev["kind"], ev["kind"])
        to_where = where(ev["box"])
        from_box = ev.get("from_box")
        from_where = where(from_box)

        lines = [f"{t}  {ev['obj_id']}  {kind}" +
                 (f" ({to_where})" if to_where else "")]

        dist_pct = path_pct = ""
        if ev["kind"] == "drop" and from_box:
            # Đi từ đâu đến đâu: hướng + khoảng cách (% đường chéo khung)
            (fx, fy), (tx, ty) = center(from_box), center(ev["box"])
            diag = (w * w + h * h) ** 0.5
            dist = ((tx - fx) ** 2 * w * w + (ty - fy) ** 2 * h * h) ** 0.5
            dist_pct = f"{dist / diag * 100:.0f}"
            path_pct = f"{ev.get('path_px', 0) / diag * 100:.0f}"
            direction = direction_text((tx - fx) * w, (ty - fy) * h)
            route = (f"{from_where} → {to_where}" if from_where
                     else "")
            lines.append(
                f"          {route}  {direction} {dist_pct}% khung".rstrip()
            )

        for i, line in enumerate(lines):
            self.event_list.insert(i, line)   # mới nhất ở trên
            color = {"pick": "#b36b00", "drop": "#1b7a1b"}.get(
                ev["kind"], "#666")
            self.event_list.itemconfig(i, fg=color)
        if self.event_list.size() > 500:
            self.event_list.delete(500, tk.END)

        # Ghi file để tra cứu lại (mở được bằng Excel)
        header = ["thoi_gian", "ma_vat", "loai_vat", "su_kien",
                  "vi_tri", "cx", "cy",
                  "tu_vi_tri", "tu_cx", "tu_cy",
                  "khoang_cach_pct", "quang_duong_pct"]
        try:
            rotate_csv_if_header_changed(EVENTS_CSV, header)
            new_file = not os.path.exists(EVENTS_CSV)
            with open(EVENTS_CSV, "a", newline="", encoding="utf-8-sig") as f:
                wr = csv.writer(f)
                if new_file:
                    wr.writerow(header)
                cx, cy = center(ev["box"])
                fcx = fcy = ""
                if from_box:
                    fcx, fcy = (f"{v:.3f}" for v in center(from_box))
                wr.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S",
                                  time.localtime(ev["time"])),
                    ev["obj_id"], ev["name"], kind, to_where,
                    # toạ độ tâm vật theo tỉ lệ 0..1 của khung hình
                    f"{cx:.3f}", f"{cy:.3f}",
                    from_where, fcx, fcy, dist_pct, path_pct,
                ])
        except OSError as e:
            print("Không ghi được events.csv:", e)

    def _on_toggle_roi_mask(self):

        if self.detector:
            self.detector.clear()   # khung cũ (thấy ngoài ROI) không còn đúng
        self._render()

    def _on_toggle_skin(self):

        if self.detector:
            self.detector.set_skin_filter(self.skin_var.get())
            self.detector.set_shadow_filter(self.shadow_var.get())
            self.detector.set_refine(self.refine_var.get())
            self.detector.set_threshold_tracking(self.refine_var.get())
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

    def toggle_threshold_view(self):

        self.thresh_view = not self.thresh_view
        self.thresh_btn.config(
            text="Xem ảnh gốc" if self.thresh_view else "Xem ảnh threshold",
            relief=tk.SUNKEN if self.thresh_view else tk.RAISED,
        )
        self._render()

    def _on_toggle_smooth(self):

        if self.detector:
            self.detector.set_smoothing(self.smooth_var.get())

    def _on_toggle_color(self):

        if self.detector:
            self.detector.set_color_tracking(self.color_track_var.get())
        if not self.color_track_var.get():
            self.color_info_var.set("")

    def _update_color_info(self):
        """Hiện ngưỡng HSV đã học; cảnh báo vật có màu giống nền."""

        if not (self.detector and self.color_track_var.get()):
            return
        with self.detector.lock:
            desc = dict(self.detector.color_desc)
        if not desc:
            self.color_info_var.set(
                "Chưa học màu (cần vật nằm yên, YOLO nhận rõ >= 0.6)"
            )
            return
        parts = []
        for oid in sorted(desc)[:3]:
            text, ok = desc[oid]
            parts.append(f"{oid}: {text}" if ok
                         else f"⚠ {oid}: màu giống nền, không bám được")
        if len(desc) > 3:
            parts.append(f"... +{len(desc) - 3} vật")
        self.color_info_var.set("   ".join(parts))

    def _format_trips(self, trips, roi_px):
        """'OBJ-0001 đang đi sang phải, về phía ROI' cho vật đang bị gắp."""

        parts = []
        for t in trips:
            if t["state"] not in (PickTracker.MOVING, PickTracker.PICKED):
                continue

            text = t["obj_id"]
            if t["state"] == PickTracker.PICKED and not t["est_box"]:
                parts.append(text + " (bị che, không rõ vị trí)")
                continue
            if t.get("src") == "mau":
                text += " [theo màu]"
            elif t.get("src") == "tay gap":
                text += " [theo tay gắp]"

            if t["heading"]:
                dx, dy = t["heading"]
                text += " đang đi " + direction_text(dx, dy)
                if roi_px is not None and t["path"]:
                    cx, cy = t["path"][-1]
                    inside = (roi_px[0] <= cx <= roi_px[2]
                              and roi_px[1] <= cy <= roi_px[3])
                    if inside:
                        text += ", đang ở trong ROI"
                    else:
                        rx = (roi_px[0] + roi_px[2]) / 2 - cx
                        ry = (roi_px[1] + roi_px[3]) / 2 - cy
                        cos = (dx * rx + dy * ry) / max(
                            (dx * dx + dy * dy) ** 0.5
                            * (rx * rx + ry * ry) ** 0.5, 1e-6)
                        text += (", về phía ROI" if cos > 0.7
                                 else ", ra xa ROI" if cos < -0.3 else "")
            else:
                text += " đang dừng"
            parts.append(text)

        return "\n".join(parts)

    def _choose_decode_reduce(self, frame):
        """Camera độ phân giải cao -> giải mã ở 1/2 hoặc 1/4.
        Giữ cạnh dài >= 960 px: vẫn đủ nét cho khung 800 px và YOLO (640)."""

        if self.decode_reduce != 1:
            return

        w = max(frame.shape[:2])
        if w >= 960 * 4:
            self.decode_reduce = 4
        elif w >= 960 * 2:
            self.decode_reduce = 2

        self.source_size = (frame.shape[1], frame.shape[0])

        # Khung từ frame cỡ gốc không khớp toạ độ frame thu nhỏ
        if self.decode_reduce != 1 and self.detector:
            self.detector.clear()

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

        if not self.trainer:
            w, h = self.source_size
            self.status_var.set(
                f"Camera gửi: {self.cam_fps:.1f} FPS ({w}x{h}) | "
                f"Hiển thị: {self.fps:.1f} FPS | Xử lý: {self.proc_ms:.0f} ms"
            )

    def _draw_centroids(self, img, thr, scale):
        """Vẽ tâm diện tích của vật đang bám bằng threshold + toạ độ.
        Toạ độ theo pixel ảnh GỐC của camera. Trả về dòng chữ cho GUI."""

        k = self.decode_reduce   # frame đang giải mã thu nhỏ 1/k
        parts = []
        for oid in sorted(thr):
            name, box, (cx, cy), area, found = thr[oid]
            X, Y = int(round(cx * k)), int(round(cy * k))
            parts.append(f"{oid} ({X}, {Y})" + ("" if found else " mất"))
            if not found:
                continue
            p = (int(cx * scale), int(cy * scale))
            cv2.drawMarker(img, p, (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(img, f"({X},{Y})", (p[0] + 8, p[1] + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1,
                        cv2.LINE_AA)
        return (f"Threshold {self.detector.thr.fps:.0f} FPS - tâm: "
                + "  ".join(parts))

    def _format_counts(self, counts):

        if not counts:
            return "Không có vật thể"

        if self.roi is None:
            return ", ".join(
                f"{k}: {i + o}" for k, (i, o) in sorted(counts.items())
            )

        return ", ".join(
            f"{k}: {i} trong / {o} ngoài ROI"
            for k, (i, o) in sorted(counts.items())
        )

    def _render(self):
        """Thu nhỏ frame mới nhất, vẽ khung vật thể + ROI rồi hiển thị.
        Vẽ trên ảnh đã thu nhỏ: nhanh hơn và nét vẽ không bị mảnh đi."""

        frame = self.base_display
        if frame is None:
            return

        h, w = frame.shape[:2]
        img, scale = fit_to_display(frame, *self.DISPLAY_SIZE)
        self.display_scale = scale

        roi_px = roi_to_pixels(self.roi, w, h)

        # Chế độ xem ảnh sau threshold (khung, ROI vẫn vẽ đè lên)
        if self.thresh_view:
            models = []
            if self.detector:
                with self.detector.lock:
                    models = list(self.detector.color_models)
            zone_px = (roi_to_pixels(self.in_zone, w, h)
                       if self.roi_mask_var.get() else None)
            zone_disp = (None if zone_px is None
                         else tuple(v * scale for v in zone_px))
            img, desc = threshold_view(
                img, models, zone_disp,
                hide_skin=self.skin_var.get(),
                bg=self.bg_model.get(img.shape),
                remove_shadow=self.shadow_var.get())
            cv2.putText(img, "THRESHOLD: " + desc, (8, img.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1,
                        cv2.LINE_AA)

        # Khung vật thể (kết quả nhận diện gần nhất, vẽ lên frame mới nhất)
        if self.detect_var.get() and self.detector:

            dets, ms, trips, grippers, masks = self.detector.get_result()

            if self.show_mask_var.get():
                draw_masks(img, masks, scale)
            draw_trips(img, trips, grippers, scale)
            self._update_color_info()
            self.held_var.set(
                "Đang gắp: " + (self._format_trips(trips, roi_px) or "-")
            )

            # Vật đang bám bằng threshold: lấy toạ độ mới nhất (realtime,
            # mỗi frame camera) thay cho kết quả của luồng nhận diện
            thr = self.detector.thr.get() if self.detector.thr_enabled else {}
            if dets is not None and thr:
                dets = [
                    (n, c, thr[oid][1] if oid in thr else b, oid, st)
                    for n, c, b, oid, st in dets
                ]

            if dets is not None:
                pkg_px = roi_to_pixels(self.pkg_zone, w, h)
                counts, ids_in, ids_out, ids_pkg = draw_detections(
                    img, dets, roi_px, scale, pkg_px
                )
                text = f"{self._format_counts(counts)}  ({ms:.0f} ms)"
                if roi_px and (ids_in or ids_out):
                    text += (
                        f"\nTrong ROI: {', '.join(ids_in) or '-'}"
                        f"  |  Ngoài ROI: {', '.join(ids_out) or '-'}"
                    )
                elif ids_in:
                    text += f"\nID: {', '.join(ids_in)}"
                if ids_pkg:
                    text += f"\nPackage_Zone: {', '.join(ids_pkg)}"
                if thr:
                    text += "\n" + self._draw_centroids(img, thr, scale)
                self.detect_info_var.set(text)
            elif not self.roi_drawing:
                self.detect_info_var.set(self.detector.status)

        # Viền In_Zone / Out_Zone
        for zone, color, label in ((self.in_zone, COLOR_IN_ZONE, "In_Zone"),
                                   (self.out_zone, COLOR_OUT_ZONE, "Out_Zone"),
                                   (self.pkg_zone, COLOR_PACKAGE,
                                    "Package_Zone")):
            zone_px = roi_to_pixels(zone, w, h)
            if zone_px and not self.roi_drag:
                zx1, zy1, zx2, zy2 = (int(v * scale) for v in zone_px)
                draw_dashed_rect(img, (zx1, zy1), (zx2, zy2), color, 6, 1)
                cv2.putText(
                    img, label, (zx1 + 4, zy2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
                )

        # Vùng ROI
        if roi_px and not self.roi_drag:
            rx1, ry1, rx2, ry2 = (int(v * scale) for v in roi_px)
            cv2.rectangle(img, (rx1, ry1), (rx2, ry2), COLOR_ROI, 2)
            cv2.putText(
                img, "ROI", (rx1 + 4, ry1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_ROI, 2
            )

        # Khung ROI đang kéo (đã theo toạ độ hiển thị)
        if self.roi_drag:
            x0, y0, x1, y1 = self.roi_drag
            cv2.rectangle(
                img,
                (min(x0, x1), min(y0, y1)),
                (max(x0, x1), max(y0, y1)),
                {"in": COLOR_IN_ZONE, "out": COLOR_OUT_ZONE,
                 "pkg": COLOR_PACKAGE}.get(
                    self.draw_target, (0, 255, 255)),
                2
            )

        photo = to_photo(img)
        if photo is None:
            return

        self.photo = photo
        self.video_label.config(image=self.photo)

    # ---------- ROI ----------

    def begin_roi(self, target="roi"):
        """target: "roi" (vùng đếm trong/ngoài), "in" (In_Zone) hoặc
        "out" (Out_Zone)."""

        name = {"in": "In_Zone", "out": "Out_Zone",
                "pkg": "Package_Zone"}.get(target, "ROI")
        if self.base_display is None:
            messagebox.showinfo(name, f"Hãy Start camera trước khi vẽ {name}.")
            return

        self._end_roi_mode()
        self.draw_target = target
        self.roi_drawing = True
        self.video_label.config(cursor="crosshair")
        btn = {"in": self.in_btn, "out": self.out_btn,
               "pkg": self.pkg_btn}.get(target, self.roi_btn)
        btn.config(relief=tk.SUNKEN, bg="#ffeb3b")
        self.detect_info_var.set(
            f"Kéo chuột trên hình để vẽ {name} (Esc để huỷ)"
        )

    def _end_roi_mode(self):

        self.roi_drawing = False
        self.roi_drag = None
        self.video_label.config(cursor="")
        for btn in (self.roi_btn, self.in_btn, self.out_btn, self.pkg_btn):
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
        self._end_roi_mode()

        if abs(x1 - x0) < 10 or abs(y1 - y0) < 10:
            self._render()
            return

        # Đổi sang toạ độ chuẩn hoá (không phụ thuộc độ phân giải)
        pw, ph = self.photo.width(), self.photo.height()
        rect = (
            min(x0, x1) / pw, min(y0, y1) / ph,
            max(x0, x1) / pw, max(y0, y1) / ph,
        )
        if self.draw_target in ("in", "out", "pkg"):
            self.set_zone(self.draw_target, rect)
        else:
            self.set_roi(rect)

    def set_roi(self, roi):

        self.roi = roi
        save_roi(roi)

        self.detect_info_var.set("")
        self._render()

    def clear_roi(self):

        self._end_roi_mode()
        self.set_roi(None)

    def set_zone(self, which, rect):
        """which: "in" (In_Zone) / "out" (Out_Zone) / "pkg" (Package_Zone).
        rect None = xoá."""

        self._end_roi_mode()
        if which == "pkg":
            # Chỉ đổi màu hiển thị, không cần theo dõi lại
            self.pkg_zone = rect
            save_roi(rect, PACKAGE_ZONE_FILE)
            self._render()
            return
        if which == "in":
            self.in_zone = rect
            save_roi(rect, IN_ZONE_FILE)
        else:
            self.out_zone = rect
            save_roi(rect, OUT_ZONE_FILE)
        if self.detector:
            self.detector.clear()   # vùng nhìn thấy đổi -> theo dõi lại
        self.detect_info_var.set("")
        self._render()

    def on_close(self):

        if self.trainer and not self.trainer.done:
            if not messagebox.askyesno(
                "Thoát", "Đang train. Dừng train và thoát?"
            ):
                return
            self.trainer.cancel()

        self.stop()
        if self.detector:
            self.detector.stop()
        self.root.destroy()


def main():

    root = tk.Tk()
    CameraApp(root, "http://192.168.1.251:8080/video")
    root.mainloop()


if __name__ == "__main__":
    main()
