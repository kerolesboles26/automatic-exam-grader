"""
exam_reader.py — قلب السيستم (معالجة الصور واستخراج الخانات وقراءة الأرقام والحروف)
---------------------------------------------------------------------------------
1) make_new_template() : يحفظ صورة الورقة الجديدة المعتمدة بصيغة PNG للطباعة بدون تغيير تصميمها
2) make_template()     : دالة التوافق القديم لرسم الهيدر الكلاسيكي/العشري
3) read_sheet()        : يكتشف علامات الأركان -> يعدّل الميل (Homography) -> يقص الخانات -> يستخرج الحبر -> يقرأ كود الطالب والدرجات الأربع
"""
from pathlib import Path
import warnings

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import hog

HERE = Path(__file__).parent
NEW_SHEET_IMAGE = HERE / "WhatsApp Image 2026-12-15 at 2.22.44 PM.jpeg"

# =========================================================
# 1) ثوابت التصميم القديم (للتوافق الخلفي فقط)
# =========================================================
W, H = 1800, 560
MARKER = 110
MARGIN = 25
BOX_W, BOX_H, GAP, DOT_GAP = 92, 120, 10, 34
SEAT_DIGITS = 6
SCORE_DIGITS = 3
SCORE_DEC_DIGITS = 2
TOTAL_DIGITS = 3
TOTAL_DEC_DIGITS = 2

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_POS = {
    0: (MARGIN, MARGIN),
    1: (W - MARGIN - MARKER, MARGIN),
    2: (W - MARGIN - MARKER, H - MARGIN - MARKER),
    3: (MARGIN, H - MARGIN - MARKER),
}


def _row(x_right, y, n, box_w=BOX_W, box_h=BOX_H, gap=GAP):
    """n خانات جنب بعض، آخرهم عند x_right."""
    x0 = x_right - n * box_w - (n - 1) * gap
    return [(x0 + i * (box_w + gap), y, box_w, box_h) for i in range(n)]


def _decimal_row(x_right, y, n_int, n_dec):
    dec_boxes = _row(x_right, y, n_dec)
    dot_x = dec_boxes[0][0] - DOT_GAP // 2
    int_boxes = _row(dec_boxes[0][0] - DOT_GAP, y, n_int)
    return int_boxes, dec_boxes, (dot_x, y + BOX_H - 16)


SEAT_Y, SCORE_Y = 170, 360
BOXES_RIGHT = 1375
SEAT_BOXES = _row(BOXES_RIGHT, SEAT_Y, SEAT_DIGITS)
SCORE_INT_BOXES, SCORE_DEC_BOXES, SCORE_DOT = _decimal_row(
    BOXES_RIGHT, SCORE_Y, SCORE_DIGITS, SCORE_DEC_DIGITS
)
TOTAL_INT_BOXES, TOTAL_DEC_BOXES, TOTAL_DOT = _decimal_row(
    SCORE_INT_BOXES[0][0] - 130, SCORE_Y, TOTAL_DIGITS, TOTAL_DEC_DIGITS
)
FIELD_LAYOUT = {
    "seat": {"int": SEAT_BOXES, "dec": [], "dot": None, "type": "digit"},
    "score": {"int": SCORE_INT_BOXES, "dec": SCORE_DEC_BOXES, "dot": SCORE_DOT, "type": "digit"},
    "total": {"int": TOTAL_INT_BOXES, "dec": TOTAL_DEC_BOXES, "dot": TOTAL_DOT, "type": "digit"},
}
FIELDS = {f: spec["int"] + spec["dec"] for f, spec in FIELD_LAYOUT.items()}

_CLASSIC_SEAT = _row(1320, SEAT_Y, SEAT_DIGITS, 110, 130, 14)
_CLASSIC_SCORE = _row(1320, SCORE_Y, SCORE_DIGITS, 110, 130, 14)
_CLASSIC_TOTAL = _row(_CLASSIC_SCORE[0][0] - 170, SCORE_Y, TOTAL_DIGITS, 110, 130, 14)

# =========================================================
# 2) ثوابت التصميم الجديد المعتمد (1536 x 1024)
# =========================================================
NEW_W, NEW_H = 1536, 1024
NEW_MARKER_RECTS = {
    0: (23, 26, 118, 115),     # أعلى اليسار
    1: (1399, 26, 116, 115),   # أعلى اليمين
    2: (1399, 877, 116, 115),  # أسفل اليمين
    3: (23, 877, 119, 115),    # أسفل اليسار
}

# الشبكات الثنائية (6x6) للعلامات الأربع في التصميم الجديد (0=أسود، 1=أبيض)
NEW_MARKER_GRIDS = {
    0: np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 1, 0],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ], dtype=np.uint8),
    1: np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ], dtype=np.uint8),
    2: np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ], dtype=np.uint8),
    3: np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ], dtype=np.uint8),
}

NEW_LAYOUT = {
    "student_code": {
        "int": [
            (57, 269, 85, 92), (154, 269, 82, 92), (247, 269, 82, 92),
            (340, 269, 82, 92), (432, 269, 82, 92), (524, 269, 82, 92),
            (616, 269, 82, 92), (707, 269, 82, 92), (799, 269, 82, 92),
            (892, 269, 82, 92), (985, 269, 82, 92), (1078, 269, 82, 92),
        ],
        "dec": [], "dot": None, "type": "code",
    },
    "oral": {
        "int": [(889, 574, 93, 79), (1002, 574, 94, 79), (1113, 574, 93, 79), (1224, 574, 94, 79)],
        "dec": [], "dot": None, "type": "digit",
    },
    "practical": {
        "int": [(219, 574, 94, 79), (332, 574, 94, 79), (444, 574, 95, 79), (557, 574, 94, 79)],
        "dec": [], "dot": None, "type": "digit",
    },
    "midterm": {
        "int": [(220, 777, 94, 76), (333, 777, 94, 76), (445, 777, 94, 76), (558, 777, 93, 76)],
        "dec": [], "dot": None, "type": "digit",
    },
    "year_work": {
        "int": [(889, 777, 93, 76), (1002, 777, 94, 76), (1113, 777, 93, 76), (1224, 777, 94, 76)],
        "dec": [], "dot": None, "type": "digit",
    },
}

NEW_FIELDS = {f: spec["int"] + spec["dec"] for f, spec in NEW_LAYOUT.items()}

LAYOUTS = {
    "new": NEW_LAYOUT,
    "decimal": FIELD_LAYOUT,
    "classic": {
        "seat": {"int": _CLASSIC_SEAT, "dec": [], "dot": None, "type": "digit"},
        "score": {"int": _CLASSIC_SCORE, "dec": [], "dot": None, "type": "digit"},
        "total": {"int": _CLASSIC_TOTAL, "dec": [], "dot": None, "type": "digit"},
    },
}


def _exclusive_points():
    def box_mask(rects):
        m = np.zeros((H, W), np.uint8)
        for x, y, w, h in rects:
            cv2.rectangle(m, (x, y), (x + w, y + h), 1, 2)
        return m

    mc = box_mask([r for spec in LAYOUTS["classic"].values() for r in spec["int"]])
    md = box_mask([r for spec in LAYOUTS["decimal"].values() for r in spec["int"] + spec["dec"]])
    k = np.ones((17, 17), np.uint8)
    c_only = box_mask([LAYOUTS["classic"]["seat"]["int"][0],
                       LAYOUTS["classic"]["seat"]["int"][1],
                       LAYOUTS["classic"]["score"]["int"][2]])
    d_only = box_mask([LAYOUTS["decimal"]["total"]["int"][0],
                       LAYOUTS["decimal"]["total"]["int"][1],
                       LAYOUTS["decimal"]["score"]["dec"][1]])
    return {
        "classic": np.nonzero((c_only > 0) & (cv2.dilate(md, k) == 0)),
        "decimal": np.nonzero((d_only > 0) & (cv2.dilate(mc, k) == 0)),
    }


_LAYOUT_POINTS = _exclusive_points()


def _detect_layout(warped):
    """يميز تلقائيًا بين الهيدر القديم (classic) والعشري (decimal)."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_dark = np.clip(cv2.GaussianBlur(gray, (41, 41), 0) - gray, 0, 80)
    local_dark = cv2.dilate(local_dark, np.ones((9, 9), np.uint8))
    return max(_LAYOUT_POINTS, key=lambda name: float(local_dark[_LAYOUT_POINTS[name]].mean()))


# =========================================================
# 3) تصدير وحفظ قالب الورقة الجديدة (والقديم للتوافق)
# =========================================================
def has_arabic_shaping():
    try:
        import arabic_reshaper  # noqa: F401
        try:
            from bidi import get_display  # noqa: F401
        except ImportError:
            from bidi.algorithm import get_display  # noqa: F401
        return True
    except ImportError:
        return False


def _arabic(text):
    try:
        import arabic_reshaper
        try:
            from bidi import get_display
        except ImportError:
            from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        return text


def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "tahoma.ttf", "Arial.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size, layout_engine=ImageFont.Layout.BASIC)
        except OSError:
            continue
    return ImageFont.load_default()


def make_new_template(path="exam_header.png", source_path=None):
    """يحفظ صورة الورقة الجديدة المعتمدة كما هي بصيغة PNG للطباعة بدون أي تعديل على تصميمها."""
    from PIL import Image
    src = Path(source_path) if source_path else NEW_SHEET_IMAGE
    if not src.exists():
        raise FileNotFoundError(f"ملف تصميم الورقة الجديدة غير موجود: {src}")
    with Image.open(src) as im:
        im.convert("RGB").save(path, format="PNG")
    return path


def make_template(path="exam_header.png", exam_title="امتحان", decimal=True):
    """للتوافق الخلفي: رسم الهيدر القديم."""
    from PIL import Image, ImageDraw
    if not has_arabic_shaping():
        warnings.warn("arabic_reshaper/python-bidi غير مثبتة؛ النص العربي قد يظهر معكوسًا.", RuntimeWarning, stacklevel=2)
    layout = LAYOUTS["decimal" if decimal else "classic"]
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    for mid, (x, y) in MARKER_POS.items():
        img.paste(Image.fromarray(cv2.aruco.generateImageMarker(ARUCO_DICT, mid, MARKER)), (x, y))

    def text_right(x_right, y, s, size=46):
        f = _font(size)
        s = _arabic(s)
        d.text((x_right - d.textlength(s, font=f), y), s, font=f, fill=0)

    text_right(W - MARKER - 70, 40, f"{exam_title}     الاسم: ........................................")
    text_right(W - MARKER - 70, SEAT_Y + 32, "رقم الجلوس:")
    text_right(W - MARKER - 70, SCORE_Y + 32, "الدرجة:")
    text_right(layout["score"]["int"][0][0] - (42 if decimal else 35), SCORE_Y + 32, "من")
    for spec in layout.values():
        for x, y, w, h in spec["int"] + spec["dec"]:
            d.rectangle([x, y, x + w, y + h], outline=0, width=4)
        if spec["dot"] is not None:
            dx, dy = spec["dot"]
            r = 8
            d.ellipse([dx - r, dy - r, dx + r, dy + r], fill=0)
    hint = "اكتب رقم واحد في كل خانة (والكسور بعد النقطة)" if decimal else "اكتب رقم واحد في كل خانة"
    text_right(layout["seat"]["int"][0][0] - 30, SEAT_Y + 42, hint, 28 if decimal else 30)
    img.save(path, format="PNG")
    return path


# =========================================================
# 4) تجهيز صورة الحرف/الرقم بنفس شكل MNIST/EMNIST + HOG
# =========================================================
def normalize_digit(ink):
    """ink: صورة رمادي، الحبر فاتح والخلفية سودا. يرجّع 28x28 متوسّط بمركز الكتلة."""
    ys, xs = np.nonzero(ink > 30)
    if len(ys) == 0:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((28, 28), np.float32)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = crop
    cy, cx = ndimage.center_of_mass(out)
    if np.isfinite(cy) and np.isfinite(cx):
        out = ndimage.shift(out, (14 - cy, 14 - cx), order=1, mode="constant")
    return np.clip(out, 0, 255).astype(np.uint8)


def digit_features(images):
    """استخراج ميزات HOG لكل صورة 28x28."""
    return np.array(
        [hog(im, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys") for im in images],
        dtype=np.float32,
    )


# =========================================================
# 5) كشف علامات الأركان وتعديل الميل (للورقة الجديدة والقديمة)
# =========================================================
def _sample_quad_grid(gray, quad):
    """يحوّل رباعي مكتشف لمصفوفة 6x6 من الأصفار والوحايد لمطابقتها مع علامات الورقة الجديدة."""
    q = np.float32(quad.reshape(4, 2))
    dst = np.float32([[0, 0], [60, 0], [60, 60], [0, 60]])
    M = cv2.getPerspectiveTransform(q, dst)
    patch = cv2.warpPerspective(gray, M, (60, 60), flags=cv2.INTER_AREA)
    _, bw = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    grid = np.zeros((6, 6), dtype=np.uint8)
    for r in range(6):
        for c in range(6):
            cell = bw[r * 10 + 3:r * 10 + 7, c * 10 + 3:c * 10 + 7]
            grid[r, c] = 1 if cell.mean() > 127 else 0
    return grid


def _match_new_sheet_markers(gray, candidates):
    """يطابق الرباعيات المرشحة مع علامات الأركان الأربعة في التصميم الجديد حتى مع الدوران."""
    matches = {}
    for q in candidates:
        pts = q.reshape(4, 2)
        bw = pts[:, 0].max() - pts[:, 0].min()
        bh = pts[:, 1].max() - pts[:, 1].min()
        if min(bw, bh) < 20 or max(bw, bh) / max(1.0, min(bw, bh)) > 1.8:
            continue
        grid = _sample_quad_grid(gray, pts)
        border = np.concatenate([grid[0, :], grid[5, :], grid[1:5, 0], grid[1:5, 5]])
        if (border == 0).sum() < 17:  # لازم حدود سوداء واضحة
            continue
        inner = grid[1:5, 1:5]
        if inner.sum() < 2 or inner.sum() > 14:
            continue

        best_mid, best_rot, best_dist, second_dist = None, 0, 99, 99
        for mid, tmpl in NEW_MARKER_GRIDS.items():
            for rot in range(4):
                rotated = np.rot90(grid, rot)
                dist = int((rotated != tmpl).sum())
                if dist < best_dist:
                    second_dist = best_dist
                    best_dist, best_mid, best_rot = dist, mid, rot
                elif dist < second_dist:
                    second_dist = dist

        if best_mid is not None and best_dist <= 2:
            # نعيد ترتيب زوايا الرباعي لتطابق الاتجاه الأصلي (TL, TR, BR, BL)
            ordered = np.roll(pts, -best_rot, axis=0)
            prev = matches.get(best_mid)
            if prev is None or best_dist < prev[0]:
                matches[best_mid] = (best_dist, ordered)
    return {mid: pts for mid, (_, pts) in matches.items()}


def detect_sheet_homography(bgr, layout=None):
    """يرجّع (Hm, sheet_kind, (target_w, target_h)) أو (None, None, None)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.02
    detector = cv2.aruco.ArucoDetector(ARUCO_DICT, params)

    def _run_detect(g):
        corners, ids, rejected = detector.detectMarkers(g)
        std = []
        if ids is not None:
            std = [(c.reshape(4, 2), int(i)) for c, i in zip(corners, ids.flatten()) if int(i) in MARKER_POS]
        cands = [c.reshape(4, 2) for c, _ in std] + [r.reshape(4, 2) for r in rejected]
        return std, cands

    std_found, all_cands = _run_detect(gray)
    new_found = _match_new_sheet_markers(gray, all_cands) if layout in (None, "new") else {}

    if (layout in (None, "new") and len(new_found) < 4) or (layout in ("classic", "decimal") and len(std_found) < 4):
        enhanced = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        std_c, cands_c = _run_detect(enhanced)
        if len(std_c) > len(std_found):
            std_found = std_c
        if layout in (None, "new"):
            new_c = _match_new_sheet_markers(enhanced, cands_c)
            if len(new_c) > len(new_found):
                new_found = new_c

    # 1) التصميم الجديد المعتمد
    if layout in (None, "new") and len(new_found) >= 2:
        use_new = (layout == "new") or (len(new_found) >= len(std_found))
        if use_new:
            def _fit_new(m_dict):
                src, dst = [], []
                for mid, pts in m_dict.items():
                    x, y, mw, mh = NEW_MARKER_RECTS[mid]
                    src += list(pts)
                    dst += [(x, y), (x + mw, y), (x + mw, y + mh), (x, y + mh)]
                H_cand, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
                if H_cand is None:
                    return None, 1e9
                proj = cv2.perspectiveTransform(np.float32(src).reshape(-1, 1, 2), H_cand).reshape(-1, 2)
                err = float(np.linalg.norm(proj - np.float32(dst), axis=1).mean())
                det = float(np.linalg.det(H_cand[:2, :2]))
                if det <= 0:
                    return None, 1e9
                return H_cand, err

            Hm, mean_err = _fit_new(new_found)
            # لو علامة واحدة سببت التواء (مثلاً دوران خاطئ على علامة مشوشة) وعندنا 3+ علامات، نستبعد العلامة الأسوأ
            if (Hm is None or mean_err > 18.0) and len(new_found) >= 3:
                best_Hm, best_err = Hm, mean_err
                for drop_id in list(new_found.keys()):
                    sub = {k: v for k, v in new_found.items() if k != drop_id}
                    H_sub, e_sub = _fit_new(sub)
                    if H_sub is not None and e_sub < best_err:
                        best_Hm, best_err = H_sub, e_sub
                Hm, mean_err = best_Hm, best_err

            if Hm is not None and mean_err <= 30.0:
                return Hm, "new", (NEW_W, NEW_H)

    # 2) التصميم القديم (classic / decimal)
    if layout != "new" and len(std_found) >= 2:
        src, dst = [], []
        for pts, mid in std_found:
            x, y = MARKER_POS[mid]
            src += list(pts)
            dst += [(x, y), (x + MARKER, y), (x + MARKER, y + MARKER), (x, y + MARKER)]
        Hm, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
        if Hm is not None:
            return Hm, "legacy", (W, H)

    return None, None, None


def find_homography(bgr, layout=None):
    """للتوافق الخلفي: يرجّع مصفوفة التحويل Hm فقط."""
    Hm, _, _ = detect_sheet_homography(bgr, layout=layout)
    return Hm


# =========================================================
# 6) محاذاة الخانات محليًا واستخراج الحبر وتنظيف الخانة
# =========================================================
_BG_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))


def _snap_card_boxes(local_dark, rects, max_w, max_h, pad=26):
    """يحاذي مجموعة خانات في نفس الصف/البطاقة على الحدود المطبوعة الفعلية مع تتبع انحناء الورقة."""
    xs = [r[0] for r in rects]
    ys = [r[1] for r in rects]
    ws = [r[2] for r in rects]
    hs = [r[3] for r in rects]
    y0, bh = int(round(np.mean(ys))), int(round(np.mean(hs)))

    best_dy, best_sy = 0, -1.0
    for dy in range(-pad, pad + 1):
        yt, yb = y0 + dy, y0 + dy + bh
        if yt < 0 or yb > max_h:
            continue
        score = sum(
            float(local_dark[yt:yt + 4, max(0, bx + 6):min(max_w, bx + bw - 6)].mean())
            + float(local_dark[yb - 4:yb, max(0, bx + 6):min(max_w, bx + bw - 6)].mean())
            for bx, bw in zip(xs, ws)
        )
        if score > best_sy:
            best_sy, best_dy = score, dy
    y_snap = y0 + best_dy

    best_dx, best_sx = 0, -1.0
    for dx in range(-pad, pad + 1):
        if xs[0] + dx < 0 or xs[-1] + ws[-1] + dx > max_w:
            continue
        score = sum(
            float(local_dark[y_snap + 6:y_snap + bh - 6, bx + dx:bx + dx + 4].mean())
            + float(local_dark[y_snap + 6:y_snap + bh - 6, bx + bw + dx - 4:bx + bw + dx].mean())
            for bx, bw in zip(xs, ws)
        )
        if score > best_sx:
            best_sx, best_dx = score, dx

    # بحث موسّع لكل خانة (±18px رأسيًا، ±7px أفقيًا) لتتبع انحناء الصفوف العريضة
    raw_dx, raw_dy = [], []
    for bx, by, bw, bbh in rects:
        b_dy, b_sy = 0, -1.0
        for dy in range(-18, 19):
            yt, yb = y_snap + dy, y_snap + dy + bbh
            if yt < 0 or yb > max_h:
                continue
            x_l, x_r = max(0, bx + best_dx + 6), min(max_w, bx + bw + best_dx - 6)
            sy = float(local_dark[yt:yt + 4, x_l:x_r].mean()) + float(local_dark[yb - 4:yb, x_l:x_r].mean())
            if sy > b_sy:
                b_sy, b_dy = sy, dy

        b_dx, b_sc = best_dx, -1.0
        yt0, yb0 = max(0, y_snap + b_dy + 6), min(max_h, y_snap + b_dy + bbh - 6)
        for dx in range(best_dx - 7, best_dx + 8):
            xl, xr = bx + dx, bx + dx + bw
            if xl < 0 or xr > max_w:
                continue
            sc = float(local_dark[yt0:yb0, xl:xl + 4].mean()) + float(local_dark[yt0:yb0, xr - 4:xr].mean())
            if sc > b_sc:
                b_sc, b_dx = sc, dx
        raw_dx.append(b_dx)
        raw_dy.append(b_dy)

    # ملاءمة منحنى تربيعي متين لمنع انحراف أي خانة بفعل خط القلم أو الظل
    if len(rects) >= 5:
        xc = np.array([bx + bw * 0.5 for bx, _, bw, _ in rects], dtype=np.float64)
        dy_arr = np.array(raw_dy, dtype=np.float64)
        coef = np.polyfit(xc, dy_arr, 2)
        pred = np.polyval(coef, xc)
        inliers = np.abs(dy_arr - pred) <= 4.0
        if inliers.sum() >= 4:
            coef = np.polyfit(xc[inliers], dy_arr[inliers], 2)
            pred = np.polyval(coef, xc)
        smooth_dy = [int(round(p)) for p in pred]
    else:
        smooth_dy = raw_dy

    snapped = []
    for (bx, by, bw, bbh), s_dy, b_dx in zip(rects, smooth_dy, raw_dx):
        b_dy, b_sy = s_dy, -1.0
        for dy in range(s_dy - 3, s_dy + 4):
            yt, yb = y_snap + dy, y_snap + dy + bbh
            if yt < 0 or yb > max_h:
                continue
            x_l, x_r = max(0, bx + b_dx + 6), min(max_w, bx + bw + b_dx - 6)
            sy = float(local_dark[yt:yt + 4, x_l:x_r].mean()) + float(local_dark[yb - 4:yb, x_l:x_r].mean())
            if sy > b_sy:
                b_sy, b_dy = sy, dy
        snapped.append((bx + b_dx, y_snap + b_dy, bw, bbh))
    return snapped


def extract_ink(cell_bgr):
    """يطلّع الحبر من الخانة (أي لون قلم) ويشيل بقايا حدود المربع والظلال. يرجّع None لو الخانة فاضية."""
    if cell_bgr.size == 0:
        return None
    gray = cell_bgr.min(axis=2).astype(np.float32)
    bg_global = float(np.percentile(gray, 90))
    if bg_global < 20:
        return None
    # تقدير الخلفية بالإغلاق المورفولوجي وتطبيع التباين النسبي لمقاومة الظلال وتدرج الإضاءة
    bg_local = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _BG_CLOSE_KERNEL), (11, 11), 0)
    ink = np.clip(bg_local - gray, 0, 255)
    rel = ink / np.maximum(bg_local, 30.0)
    if float(ink.max()) < max(24.0, 0.18 * bg_global) or float(rel.max()) < 0.22:
        return None
    mask = (rel > max(0.14, 0.38 * float(rel.max()))).astype(np.uint8)
    h, w = mask.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area < 0.004 * h * w:
            continue
        on_x_edge = x <= int(0.10 * w) or x + bw >= w - int(0.10 * w)
        on_y_edge = y <= int(0.10 * h) or y + bh >= h - int(0.10 * h)
        vline = bw <= 0.18 * w and bh >= 0.45 * h and on_x_edge
        hline = bh <= 0.18 * h and bw >= 0.30 * w and on_y_edge
        # إزالة أشرطة الحدود الممتدة بعرض/ارتفاع الخانة بالكامل حتى لو انزاحت قليلاً للداخل بسبب تقوّس الورقة
        full_hbar = bh <= 0.20 * h and bw >= 0.75 * w and (y <= int(0.20 * h) or y + bh >= h - int(0.20 * h))
        full_vbar = bw <= 0.20 * w and bh >= 0.75 * h and (x <= int(0.20 * w) or x + bw >= w - int(0.20 * w))
        if vline or hline or full_hbar or full_vbar:
            continue
        keep[lab == k] = 1
    fill_ratio = float(keep.mean())
    if fill_ratio < 0.014 or fill_ratio > 0.55:
        return None
    ys, _ = np.nonzero(keep)
    # أي رقم أو حرف حقيقي داخل الخانة يشغل ارتفاعًا لا يقل عن 22% من الخانة المقصوصة
    if (ys.max() - ys.min() + 1) < 0.22 * h:
        return None
    stroke = 2 * np.percentile(cv2.distanceTransform(keep, cv2.DIST_L2, 3)[keep > 0], 90)
    need = int(round(0.11 * (ys.max() - ys.min() + 1) - stroke))
    if need >= 2:
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (need, need)))
    return keep * 255


def leftover_mark(cell_bgr):
    """يفرّق بين خانة فاضية (None) وعلامة عشرية ("dot") وحبر آخر ("unknown")."""
    if cell_bgr.size == 0:
        return None
    gray = cell_bgr.min(axis=2)
    mask = (gray < 0.65 * np.percentile(gray, 90)).astype(np.uint8)
    h, w = mask.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    parts = [
        (bw, bh, area) for x, y, bw, bh, area in stats[1:n]
        if x > 0 and y > 0 and x + bw < w and y + bh < h and area >= max(18, 0.004 * h * w)
    ]
    if not parts:
        return None
    if all(bw < 0.28 * w and bh < 0.28 * h and area > 0.6 * bw * bh for bw, bh, area in parts):
        return "dot"
    return "unknown"


_COLORS = {"ok": (0, 150, 0), "review": (0, 190, 230), "reject": (0, 0, 220)}


def annotate_sheet(result, threshold=0.85, box_status=None):
    """
    يرسم على صورة الورقة المعدّلة المربعات المكتشفة والقراءة ونسبة الثقة.
    إذا مُرر box_status: يُحدَّد اللون بناءً على نجاح التحقق (أخضر=سليم/موثق، أحمر=خطأ أو يحتاج مراجعة).
    """
    vis = result["warped"].copy()
    layout = LAYOUTS[result["layout"]]
    boxes_map = result.get("boxes")
    for d in result["digits"]:
        key = (d["field"], d["part"], d["box"])
        if boxes_map and d["field"] in boxes_map:
            x, y, w, h = boxes_map[d["field"]][d["part"]][d["box"]]
        else:
            x, y, w, h = layout[d["field"]][d["part"]][d["box"]]
        state = box_status.get(key) if box_status is not None else None
        if state is None:
            state = "ok" if d["conf"] >= threshold else "review"
        color = _COLORS[state]
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        label = d.get("label", d.get("digit", "?"))
        cv2.putText(
            vis, f"{label} ({int(d['conf'] * 100)}%)", (x + 2, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA,
        )
    for m in result.get("marks", []):
        x, y, w, h = boxes_map[m["field"]]["int"][m["box"]]
        state = (box_status or {}).get((m["field"], "int", m["box"]), "ok")
        cv2.rectangle(vis, (x, y), (x + w, y + h), _COLORS[state], 2)
    return vis


def _unpack_models(model, char_model=None):
    """يدعم تمرير موديل واحد أو bundle يحتوي على موديل الأرقام وموديل الحروف."""
    if isinstance(model, dict):
        d_mod = model.get("digit_model", model.get("model"))
        c_mod = char_model or model.get("char_model", d_mod)
        return d_mod, c_mod
    return model, char_model or model


def read_sheet(bgr, model, max_side=2000, layout=None, char_model=None):
    """يقرأ صورة الورقة ويرجّع الحقول المستخرجة ونسب الثقة وصورة الورقة بعد التعديل."""
    digit_model, code_model = _unpack_models(model, char_model)
    s = max_side / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    Hm, kind, target_size = detect_sheet_homography(bgr, layout=layout)
    if Hm is None:
        return {"ok": False, "error": "لم يتم العثور على علامات الأركان الأربعة في الورقة"}
    warped = cv2.warpPerspective(bgr, Hm, target_size, borderValue=(255, 255, 255))

    if kind == "new":
        layout_name = "new"
    else:
        layout_name = layout if layout in ("classic", "decimal") else _detect_layout(warped)
    active_layout = LAYOUTS[layout_name]

    # محاذاة الخانات محليًا للورقة الجديدة لتفادي تقوّس الورق أو انزياح الحدود
    snapped_boxes = {}
    if layout_name == "new":
        wgray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
        local_dark = np.clip(cv2.GaussianBlur(wgray, (31, 31), 0) - wgray, 0, 255)
        for field, spec in active_layout.items():
            snapped_boxes[field] = {
                "int": _snap_card_boxes(local_dark, spec["int"], NEW_W, NEW_H),
                "dec": [],
            }
    else:
        for field, spec in active_layout.items():
            snapped_boxes[field] = {"int": spec["int"], "dec": spec["dec"]}

    marks = []
    code_cells, code_where = [], []
    digit_cells, digit_where = [], []
    for field, spec in active_layout.items():
        ftype = spec.get("type", "digit")
        for part in ("int", "dec"):
            for i, (x, y, w, h) in enumerate(snapped_boxes[field][part]):
                p = int((0.10 if ftype == "code" else 0.12) * w)
                cell = warped[y + p:y + h - p, x + p:x + w - p]
                mark = leftover_mark(cell)
                ink = None if mark == "dot" else extract_ink(cell)
                if ink is None and mark:
                    marks.append({"field": field, "box": i, "kind": mark})
                if ink is not None and (img := normalize_digit(ink)) is not None:
                    if ftype == "code":
                        code_cells.append(img)
                        code_where.append((field, part, i))
                    else:
                        digit_cells.append(img)
                        digit_where.append((field, part, i))

    result = {"ok": True, "layout": layout_name, "warped": warped, "boxes": snapped_boxes, "digits": [], "marks": marks}
    for field in active_layout:
        result[field], result[field + "_conf"], result[field + "_margin"] = None, None, None

    per_field = {f: {"int": [], "dec": []} for f in active_layout}

    # كل خانة تُقرأ بالموديلين. موضع الخانة يحدد الفئات المسموحة:
    # أول خانتين في الكود حروف (ca)، والباقي أرقام، وآخر خانة مكتوبة قد تكون T.
    cells, where = code_cells + digit_cells, code_where + digit_where
    if cells:
        feats = digit_features(cells)
        d_classes = [str(c) for c in digit_model.classes_]
        d_all = digit_model.predict_proba(feats)
        c_classes = [str(c) for c in code_model.classes_]
        c_all = code_model.predict_proba(feats)
        has_letters = any(not c.isdigit() for c in c_classes)
        digit_idx = [k for k, c in enumerate(c_classes) if c.isdigit()]
        last_code_box = max((i for _, _, i in code_where), default=-1)
        for (field, part, i), img, dp, cp in zip(where, cells, d_all, c_all):
            c_top = c_classes[int(cp.argmax())]
            is_letter = field == "student_code" and (i < 2 or (i == last_code_box and c_top == "T"))
            if is_letter and has_letters:
                classes, p = c_classes, cp
                label = c_top.lower() if i < 2 else c_top
                other, agree = None, True
            else:
                classes, p = d_classes, dp
                label = d_classes[int(dp.argmax())]
                other = c_classes[max(digit_idx, key=lambda k: cp[k])]
                agree = other == label
            order = np.argsort(p)[::-1]
            conf = float(p[order[0]])
            alt_label, alt_conf = classes[int(order[1])], float(p[order[1]])
            margin = conf - alt_conf
            per_field[field][part].append((i, label, conf, margin))
            result["digits"].append({
                "field": field, "part": part, "box": i,
                "label": label, "digit": label, "conf": conf,
                "alt_label": alt_label, "alt_conf": alt_conf, "margin": margin,
                "top_k": [(classes[int(k)], float(p[k])) for k in order[:3]],
                "other_label": other, "agree": agree, "image": img,
            })

    for m in marks:
        if m["kind"] == "dot" and m["field"] != "student_code":
            per_field[m["field"]]["int"].append((m["box"], ".", 1.0, 1.0))

    for field, parts in per_field.items():
        int_items = sorted(parts["int"])
        dec_items = sorted(parts["dec"])
        if not int_items and not dec_items:
            continue
        int_str = "".join(d for _, d, _, _ in int_items)
        dec_str = ""
        if dec_items:
            dec_map = {i: d for i, d, _, _ in dec_items}
            dec_str = "".join(dec_map.get(k, "0") for k in range(max(dec_map) + 1))
            if not int_str:
                int_str = "0"
        result[field] = f"{int_str}.{dec_str}" if dec_str else int_str
        result[field + "_conf"] = min(c for _, _, c, _ in int_items + dec_items)
        result[field + "_margin"] = min(m for _, _, _, m in int_items + dec_items)

    return result


if __name__ == "__main__":
    print("Saved new printable sheet:", make_new_template())
