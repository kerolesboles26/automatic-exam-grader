"""
train_model.py — تدريب ومقارنة 9 خوارزميات على بيانات MNIST + تدريب نموذج الحروف والأرقام (كود الطالب)
---------------------------------------------------------------------------------------------------
الخوارزميات الخاضعة للإشراف (8 مصنفات تستخدم نفس بيانات التدريب والاختبار وبروتوكول التقييم):
  1. K-Nearest Neighbors (KNN)
  2. Logistic Regression
  3. Random Forest
  4. MLP Classifier
  5. Naive Bayes (GaussianNB - تباين قطري مستقل)
  6. Bayes Classifier (GaussianBayesClassifier - مصفوفة تباين كاملة لكل فئة + PCA)
  7. Support Vector Machine (Calibrated RBF SVC داخل فضاء PCA)
  8. Discriminant Functions (LinearDiscriminantAnalysis - دوال تمييز خطية)

التعلم غير الخاضع للإشراف (1 خوارزمية تجميع، تُقيَّم بمقاييس التجميع فقط ولا تدخل في اختيار المصنف):
  9. Clustering (K-Means داخل فضاء PCA - يُقيَّم بـ Silhouette Score و ARI و NMI)

المخرجات:
  - digit_model.joblib     : أفضل مصنف للأرقام (0-9)
  - char_model.joblib      : مصنف الحروف والأرقام (0-9 + A-Z) لقراءة أكواد الطلاب (CA...)
  - model_comparison.csv   : جدول المقارنة الكامل لجميع الخوارزميات الـ 9
  - model_meta.json        : إعدادات التدريب والمعالجة ونتائج التقييم
"""
import gzip
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import cv2
import numpy as np
from joblib import dump
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import sklearn

from classifiers import GaussianBayesClassifier
from exam_reader import digit_features, normalize_digit

HERE = Path(__file__).parent
DATA_DIR = HERE / "MNIST_Data"
EMNIST_DIR = HERE / "EMNIST_Data"

MIRRORS = [
    "https://azureopendatastorage.blob.core.windows.net/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]
EMNIST_MIRRORS = [
    "https://huggingface.co/datasets/Royc30ne/emnist-letters/resolve/main/",
]
EMNIST_FILES = [
    "emnist-letters-train-images-idx3-ubyte.gz",
    "emnist-letters-train-labels-idx1-ubyte.gz",
    "emnist-letters-test-images-idx3-ubyte.gz",
    "emnist-letters-test-labels-idx1-ubyte.gz",
]

# خطوط النظام المستخدمة كبديل عند عدم توفر ملفات EMNIST محليًا
TRAIN_FONT_NAMES = [
    "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf",
    "consola.ttf", "georgia.ttf", "times.ttf", "timesbd.ttf",
    "verdana.ttf", "Candara.ttf", "segoesc.ttf", "mvboli.ttf", "Gabriola.ttf",
]
TEST_FONT_NAMES = [
    "Inkfree.ttf", "segoepr.ttf", "comic.ttf", "tahoma.ttf",
]


def download_mnist():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        path = DATA_DIR / f
        if path.exists() and path.stat().st_size > 0:
            continue
        tmp = path.with_suffix(".gz.part")
        for base in MIRRORS:
            try:
                print("Downloading", f)
                urllib.request.urlretrieve(base + f, tmp)
                with gzip.open(tmp, "rb") as gz:
                    gz.read(16)
                os.replace(tmp, path)
                break
            except Exception as e:
                print("  failed from", base, "->", e)
                if tmp.exists():
                    tmp.unlink()


def download_emnist():
    """يحمل ملفات EMNIST Letters ويحفظها محليًا في EMNIST_Data/ مع التحقق من سلامة ضغط GZIP."""
    EMNIST_DIR.mkdir(parents=True, exist_ok=True)
    for f in EMNIST_FILES:
        path = EMNIST_DIR / f
        if path.exists() and path.stat().st_size > 0:
            continue
        tmp = path.with_suffix(".gz.part")
        for base in EMNIST_MIRRORS:
            try:
                print("Downloading EMNIST:", f)
                req = urllib.request.Request(base + f, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                with gzip.open(tmp, "rb") as gz:
                    gz.read(8)
                os.replace(tmp, path)
                break
            except Exception as e:
                print("  EMNIST download failed from", base, "->", e)
                if tmp.exists():
                    tmp.unlink()


def load_idx(path, transpose_2d=False):
    with gzip.open(path, "rb") as f:
        ndim = struct.unpack(">I", f.read(4))[0] & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        arr = np.frombuffer(f.read(), np.uint8).reshape(dims)
        if transpose_2d and arr.ndim == 3:
            arr = np.transpose(arr, (0, 2, 1))
        return arr


def augment_one(im, seed):
    rng = np.random.default_rng(seed)
    im = ndimage.rotate(im, rng.uniform(-15, 15), reshape=False, order=1)
    sx = rng.uniform(0.7, 1.3)
    im = cv2.resize(im, (max(8, int(28 * sx)), 28))
    if rng.random() < 0.4:
        im = cv2.dilate(im, np.ones((2, 2), np.uint8))
    out = normalize_digit(im)
    return out if out is not None else cv2.resize(im, (28, 28))


def extract_hog_parallel(X):
    return digit_features(X)


def _resolve_fonts(font_names):
    fonts = []
    win_fonts = Path(r"C:\Windows\Fonts")
    for name in font_names:
        for cand in (win_fonts / name, Path(name)):
            if cand.exists():
                fonts.append(str(cand))
                break
    return fonts


def _render_char_sample(ch, font_path, seed):
    rng = np.random.default_rng(seed)
    canvas = Image.new("L", (48, 48), 0)
    draw = ImageDraw.Draw(canvas)
    size = int(rng.integers(26, 36))
    font = ImageFont.truetype(font_path, size)
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (48 - tw) // 2 - bbox[0]
    y = (48 - th) // 2 - bbox[1]
    draw.text((x, y), ch, fill=255, font=font)
    arr = np.array(canvas, dtype=np.uint8)

    # تحويل هندسي وتشويه يحاكي اختلاف خط اليد
    angle = rng.uniform(-18, 18)
    arr = ndimage.rotate(arr, angle, reshape=False, order=1)
    sx, sy = rng.uniform(0.72, 1.28), rng.uniform(0.80, 1.20)
    arr = cv2.resize(arr, (max(10, int(48 * sx)), max(10, int(48 * sy))))
    if rng.random() < 0.35:
        arr = cv2.dilate(arr, np.ones((2, 2), np.uint8))
    elif rng.random() < 0.25:
        arr = cv2.erode(arr, np.ones((2, 2), np.uint8))
    # محاكاة خطوة توحيد سُمك الخط الموجودة في extract_ink داخل exam_reader.py
    if rng.random() < 0.5:
        keep = (arr > 60).astype(np.uint8)
        ys, _ = np.nonzero(keep)
        if len(ys) > 0:
            stroke = 2 * np.percentile(cv2.distanceTransform(keep, cv2.DIST_L2, 3)[keep > 0], 90)
            need = int(round(0.11 * (ys.max() - ys.min() + 1) - stroke))
            if need >= 2:
                arr = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (need, need))) * 255
    out = normalize_digit(arr)
    return out if out is not None else cv2.resize(arr, (28, 28))


def build_font_letters(n_train_per_char=400, n_test_per_char=120):
    """يولّد بيانات حروف A-Z من خطوط النظام مع فصل صارم بين خطوط التدريب وخطوط الاختبار."""
    train_fonts = _resolve_fonts(TRAIN_FONT_NAMES)
    test_fonts = _resolve_fonts(TEST_FONT_NAMES)
    if not train_fonts or not test_fonts:
        return None, None, None, None, 0, 0

    letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    X_tr_list, y_tr_list = [], []
    X_te_list, y_te_list = [], []

    for ci, ch in enumerate(letters):
        for k in range(n_train_per_char):
            fp = train_fonts[k % len(train_fonts)]
            glyph = ch.lower() if (ch in ("A", "C", "T") and (k % 5) < 3) else ch
            X_tr_list.append(_render_char_sample(glyph, fp, seed=10000 + ci * 2000 + k))
            y_tr_list.append(ch)
        for k in range(n_test_per_char):
            fp = test_fonts[k % len(test_fonts)]
            glyph = ch.lower() if (ch in ("A", "C", "T") and k % 3 == 0) else ch
            X_te_list.append(_render_char_sample(glyph, fp, seed=900000 + ci * 2000 + k))
            y_te_list.append(ch)

    return (
        np.array(X_tr_list, dtype=np.uint8),
        np.array(y_tr_list),
        np.array(X_te_list, dtype=np.uint8),
        np.array(y_te_list),
        len(train_fonts),
        len(test_fonts),
    )


def load_or_build_letters(n_train_per_char=1800, n_test_per_char=120, emnist_per_class=2000, font_train_per_class=400):
    """
    يدمج EMNIST Letters الحقيقية (Train فقط في التدريب، Test فقط في التقييم المستقل)
    مع بيانات الحروف متعددة الخطوط مع فصل صارم للخطوط.
    """
    letters_tr_img = EMNIST_DIR / "emnist-letters-train-images-idx3-ubyte.gz"
    letters_tr_lbl = EMNIST_DIR / "emnist-letters-train-labels-idx1-ubyte.gz"
    letters_te_img = EMNIST_DIR / "emnist-letters-test-images-idx3-ubyte.gz"
    letters_te_lbl = EMNIST_DIR / "emnist-letters-test-labels-idx1-ubyte.gz"

    if not all(p.exists() for p in (letters_tr_img, letters_tr_lbl, letters_te_img, letters_te_lbl)):
        try:
            download_emnist()
        except Exception:
            pass

    if all(p.exists() for p in (letters_tr_img, letters_tr_lbl, letters_te_img, letters_te_lbl)):
        X_tr_raw = load_idx(letters_tr_img, transpose_2d=True)
        y_tr_idx = load_idx(letters_tr_lbl)  # 1..26 -> A..Z
        X_te_raw = load_idx(letters_te_img, transpose_2d=True)
        y_te_idx = load_idx(letters_te_lbl)

        def _norm_batch(arr):
            out = []
            for im in arr:
                nm = normalize_digit(im)
                out.append(nm if nm is not None else im)
            return np.array(out, dtype=np.uint8)

        y_em_tr = np.array([chr(ord("A") + int(i) - 1) for i in y_tr_idx])
        y_em_te = np.array([chr(ord("A") + int(i) - 1) for i in y_te_idx])
        # نأخذ شريحة متوازنة من EMNIST Train مع زيادة طفيفة لـ A و C، ونترك EMNIST Test كاملًا للتقييم المستقل
        X_em_tr_sub, y_em_tr_sub = stratified_subset(X_tr_raw, y_em_tr, per_class=emnist_per_class, seed=42)
        X_em_tr_norm = _norm_batch(X_em_tr_sub)
        X_em_te_norm = _norm_batch(X_te_raw)

        # دمج بيانات الحروف متعددة الخطوط (خطوط التدريب فقط، وخطوط الاختبار مفصولة)
        X_f_tr, y_f_tr, X_f_te, y_f_te, n_tr_f, n_te_f = build_font_letters(font_train_per_class, n_test_per_char)
        if X_f_tr is not None:
            X_tr_comb = np.concatenate([X_em_tr_norm, X_f_tr])
            y_tr_comb = np.concatenate([y_em_tr_sub, y_f_tr])
            src = (
                f"EMNIST Letters ({len(X_em_tr_norm)} train / {len(X_em_te_norm)} test) "
                f"+ Multi-font ({len(X_f_tr)} train from {n_tr_f} fonts / {len(X_f_te)} test from {n_te_f} unseen fonts)"
            )
        else:
            X_tr_comb, y_tr_comb = X_em_tr_norm, y_em_tr_sub
            src = f"EMNIST Letters ({len(X_em_tr_norm)} train / {len(X_em_te_norm)} test)"

        return X_tr_comb, y_tr_comb, X_em_te_norm, y_em_te, src

    X_f_tr, y_f_tr, X_f_te, y_f_te, n_tr_f, n_te_f = build_font_letters(n_train_per_char, n_test_per_char)
    if X_f_tr is None:
        raise RuntimeError("لم يتم العثور على EMNIST_Data ولا خطوط النظام لتوليد بيانات الحروف")
    source_note = (
        f"Multi-font augmented synthetic fallback ({n_tr_f} train fonts vs "
        f"{n_te_f} unseen test fonts; EMNIST_Data not present locally)"
    )
    return X_f_tr, y_f_tr, X_f_te, y_f_te, source_note


def stratified_subset(X, y, per_class, seed=42):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        c_idx = np.where(y == c)[0]
        take = min(per_class, len(c_idx))
        idx.append(rng.choice(c_idx, size=take, replace=False))
    all_idx = np.concatenate(idx)
    rng.shuffle(all_idx)
    return X[all_idx], y[all_idx]


def main():
    download_mnist()
    X_train_full = load_idx(DATA_DIR / "train-images-idx3-ubyte.gz")
    y_train_full = load_idx(DATA_DIR / "train-labels-idx1-ubyte.gz")
    X_test = load_idx(DATA_DIR / "t10k-images-idx3-ubyte.gz")
    y_test = load_idx(DATA_DIR / "t10k-labels-idx1-ubyte.gz")
    print(f"MNIST loaded -> Train: {X_train_full.shape}, Test: {X_test.shape}")

    # تقسيم متوازن موحد (12,000 أصلية + 12,000 معززة = 24,000) لتقييم جميع المصنفات الـ 8 على نفس البروتوكول
    X_sub, y_sub = stratified_subset(X_train_full, y_train_full, per_class=1200, seed=42)
    t0 = time.time()
    X_sub_aug = np.array([augment_one(im, 5000 + i) for i, im in enumerate(X_sub)], dtype=np.uint8)
    X_bench = np.concatenate([X_sub, X_sub_aug])
    y_bench = np.concatenate([y_sub, y_sub])
    X_test_aug = np.array([augment_one(im, 10**6 + i) for i, im in enumerate(X_test)], dtype=np.uint8)
    print(f"Benchmark dataset ready: Train={len(X_bench)}, Test={len(X_test)}, AugTest={len(X_test_aug)} ({time.time() - t0:.1f}s)")

    t0 = time.time()
    F_bench = extract_hog_parallel(X_bench)
    F_test = extract_hog_parallel(X_test)
    F_test_aug = extract_hog_parallel(X_test_aug)
    print(f"HOG extracted: {F_bench.shape} ({time.time() - t0:.1f}s)")

    # ---------- 1) مقارنة المصنفات الخاضعة للإشراف (8 مصنفات) ----------
    supervised_specs = [
        ("KNN", KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
         "KNeighborsClassifier(n_neighbors=5, weights='distance') on HOG"),
        ("Logistic Regression", LogisticRegression(max_iter=2000),
         "LogisticRegression(max_iter=2000) linear multinomial log-odds on HOG"),
        ("Random Forest", RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42),
         "RandomForestClassifier(n_estimators=150) bagged tree ensemble on HOG"),
        ("MLP", MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=100, random_state=42),
         "MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True) neural network on HOG"),
        ("Naive Bayes", GaussianNB(var_smoothing=1e-2),
         "GaussianNB(var_smoothing=1e-2) diagonal conditional-independence covariance"),
        ("Bayes Classifier", GaussianBayesClassifier(n_components=64, reg=0.05),
         "GaussianBayesClassifier(n_components=64, reg=0.05) full class-specific covariance MAP in PCA"),
        ("SVM", make_pipeline(StandardScaler(), PCA(n_components=120, random_state=42),
                              CalibratedClassifierCV(SVC(C=5.0, kernel="rbf", cache_size=1000), cv=2, ensemble=False)),
         "Calibrated RBF SVC(C=5.0, cv=2) on StandardScaler + PCA(120) HOG"),
        ("Discriminant Functions", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
         "LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto') shared-covariance linear discriminant"),
    ]

    rows = []
    trained_models = {}
    for name, clf, impl_desc in supervised_specs:
        t = time.time()
        clf.fit(F_bench, y_bench)
        fit_t = time.time() - t

        t = time.time()
        y_pred = clf.predict(F_test)
        pred_ms = (time.time() - t) / len(F_test) * 1000.0
        y_pred_aug = clf.predict(F_test_aug)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        acc_aug = accuracy_score(y_test, y_pred_aug)
        score = 0.5 * acc + 0.5 * acc_aug

        rows.append({
            "Model": name,
            "Type": "Supervised",
            "Eligible_For_Selection": True,
            "Accuracy": round(acc * 100, 2),
            "Precision": round(prec * 100, 2),
            "Recall": round(rec * 100, 2),
            "F1_Score": round(f1 * 100, 2),
            "Augmented_Accuracy": round(acc_aug * 100, 2),
            "Selection_Score": round(score * 100, 2),
            "Silhouette_Score": None,
            "ARI": None,
            "NMI": None,
            "Train_Time_s": round(fit_t, 2),
            "Predict_ms_per_sample": round(pred_ms, 4),
            "Implementation": impl_desc,
        })
        trained_models[name] = clf
        print(f"{name:22s} Acc={acc:.2%} Prec={prec:.2%} Rec={rec:.2%} F1={f1:.2%} AugAcc={acc_aug:.2%} ({fit_t:.1f}s)")

    # ---------- 2) خوارزمية التجميع غير الخاضعة للإشراف (K-Means) ----------
    t = time.time()
    km_pipe = make_pipeline(StandardScaler(), PCA(n_components=48, random_state=42))
    Z_km_tr = km_pipe.fit_transform(F_bench)
    kmeans = KMeans(n_clusters=len(np.unique(y_bench)), n_init=10, random_state=42)
    kmeans.fit(Z_km_tr)  # تدريب بدون أي labels
    km_fit_t = time.time() - t

    t = time.time()
    Z_km_te = km_pipe.transform(F_test)
    clusters = kmeans.predict(Z_km_te)
    km_pred_ms = (time.time() - t) / len(F_test) * 1000.0
    sil = float(silhouette_score(Z_km_te, clusters))
    ari = float(adjusted_rand_score(y_test, clusters))
    nmi = float(normalized_mutual_info_score(y_test, clusters))
    print(f"{'K-Means (Clustering)':22s} Silhouette={sil:.4f} ARI={ari:.4f} NMI={nmi:.4f} ({km_fit_t:.1f}s)")

    rows.append({
        "Model": "K-Means Clustering",
        "Type": "Unsupervised Clustering",
        "Eligible_For_Selection": False,
        "Accuracy": None,
        "Precision": None,
        "Recall": None,
        "F1_Score": None,
        "Augmented_Accuracy": None,
        "Selection_Score": None,
        "Silhouette_Score": round(sil, 4),
        "ARI": round(ari, 4),
        "NMI": round(nmi, 4),
        "Train_Time_s": round(km_fit_t, 2),
        "Predict_ms_per_sample": round(km_pred_ms, 4),
        "Implementation": "Unsupervised KMeans(n_clusters=10, n_init=10) on StandardScaler + PCA(48) HOG (no labels)",
    })

    # اختيار أفضل مصنف خاضع للإشراف بناءً على متوسط الدقة العادية والدقة المعززة
    supervised_rows = [r for r in rows if r["Eligible_For_Selection"]]
    supervised_rows.sort(key=lambda r: (r["Selection_Score"], r["F1_Score"]), reverse=True)
    best_row = supervised_rows[0]
    best_name = best_row["Model"]
    best_digit_model = trained_models[best_name]
    print(f"\nBest supervised classifier: {best_name} (Selection_Score={best_row['Selection_Score']}%)")

    # حفظ أفضل مصنف للأرقام
    dump(best_digit_model, HERE / "digit_model.joblib")

    # حفظ جدول المقارنة الكامل
    import pandas as pd
    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(HERE / "model_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------- 3) تدريب نموذج الحروف والأرقام (0-9 + A-Z) لكود الطالب ----------
    print("\nTraining alphanumeric character model (0-9 + A-Z) for student codes...")
    X_let_tr, y_let_tr, X_let_te, y_let_te, letter_src = load_or_build_letters()
    # توازن الأرقام مع الحروف (1200 لكل فئة) لتفادي انحياز الشبكة للأرقام مثل 6 و4 بدل C وA
    X_dig_tr, y_dig_tr = stratified_subset(X_bench, y_bench, per_class=1200, seed=7)
    y_dig_tr_str = np.array([str(v) for v in y_dig_tr])
    X_char_tr = np.concatenate([X_dig_tr, X_let_tr])
    y_char_tr = np.concatenate([y_dig_tr_str, y_let_tr])

    t = time.time()
    F_char_tr = extract_hog_parallel(X_char_tr)
    F_let_te = extract_hog_parallel(X_let_te)
    char_clf = MLPClassifier(hidden_layer_sizes=(320,), early_stopping=True, max_iter=120, random_state=42)
    char_clf.fit(F_char_tr, y_char_tr)
    char_fit_t = time.time() - t

    char_digit_acc = accuracy_score(np.array([str(v) for v in y_test]), char_clf.predict(F_test))
    char_letter_acc = accuracy_score(y_let_te, char_clf.predict(F_let_te))
    cat_mask = np.isin(y_let_te, ["C", "A", "T"])
    char_cat_acc = accuracy_score(y_let_te[cat_mask], char_clf.predict(F_let_te[cat_mask])) if cat_mask.any() else None

    print(
        f"Char model (36 classes 0-9, A-Z) trained in {char_fit_t:.1f}s | "
        f"MNIST Digits Acc={char_digit_acc:.2%} | Letter Test Acc={char_letter_acc:.2%} | "
        f"C/A/T Acc={char_cat_acc:.2%}"
    )
    dump(char_clf, HERE / "char_model.joblib")

    meta = {
        "sklearn_version": sklearn.__version__,
        "selection_criterion": "0.5 * Accuracy (MNIST 10k) + 0.5 * Augmented_Accuracy (Augmented MNIST 10k)",
        "selected_digit_model": best_name,
        "selected_digit_metrics": best_row,
        "benchmark_protocol": {
            "train_samples": int(len(X_bench)),
            "test_samples": int(len(X_test)),
            "augmented_test_samples": int(len(X_test_aug)),
            "hog_params": {"orientations": 9, "pixels_per_cell": [4, 4], "cells_per_block": [2, 2], "block_norm": "L2-Hys"},
        },
        "char_model": {
            "classes": [str(c) for c in char_clf.classes_],
            "train_samples": int(len(X_char_tr)),
            "letter_source": letter_src,
            "mnist_digit_accuracy": round(char_digit_acc * 100, 2),
            "letter_test_accuracy": round(char_letter_acc * 100, 2),
            "cat_letter_accuracy": round(char_cat_acc * 100, 2) if char_cat_acc is not None else None,
            "train_time_s": round(char_fit_t, 2),
        },
    }
    (HERE / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved digit_model.joblib, char_model.joblib, model_comparison.csv, model_meta.json")


if __name__ == "__main__":
    import sys
    if "--char-only" in sys.argv:
        download_mnist()
        X_train_full = load_idx(DATA_DIR / "train-images-idx3-ubyte.gz")
        y_train_full = load_idx(DATA_DIR / "train-labels-idx1-ubyte.gz")
        X_test = load_idx(DATA_DIR / "t10k-images-idx3-ubyte.gz")
        y_test = load_idx(DATA_DIR / "t10k-labels-idx1-ubyte.gz")
        # 2500 أصلية + 1000 معززة لكل رقم = 3500 لكل رقم (35,000 عينة) للموازنة مع EMNIST + الخطوط
        X_sub, y_sub = stratified_subset(X_train_full, y_train_full, per_class=2500, seed=42)
        X_sub_aug_raw, y_sub_aug_raw = stratified_subset(X_train_full, y_train_full, per_class=1000, seed=99)
        X_sub_aug = np.array([augment_one(im, 5000 + i) for i, im in enumerate(X_sub_aug_raw)], dtype=np.uint8)
        X_dig_tr = np.concatenate([X_sub, X_sub_aug])
        y_dig_tr = np.concatenate([y_sub, y_sub_aug_raw])

        F_test = extract_hog_parallel(X_test)
        X_let_tr, y_let_tr, X_let_te, y_let_te, letter_src = load_or_build_letters()
        X_char_tr = np.concatenate([X_dig_tr, X_let_tr])
        y_char_tr = np.concatenate([np.array([str(v) for v in y_dig_tr]), y_let_tr])
        print(f"Char training set: digits={len(X_dig_tr)}, letters={len(X_let_tr)}, total={len(X_char_tr)}", flush=True)
        t = time.time()
        F_char_tr = extract_hog_parallel(X_char_tr)
        F_let_te = extract_hog_parallel(X_let_te)
        char_clf = MLPClassifier(hidden_layer_sizes=(384, 128), early_stopping=True, max_iter=100, random_state=42)
        char_clf.fit(F_char_tr, y_char_tr)
        char_fit_t = time.time() - t
        char_digit_acc = accuracy_score(np.array([str(v) for v in y_test]), char_clf.predict(F_test))
        char_letter_acc = accuracy_score(y_let_te, char_clf.predict(F_let_te))
        cat_mask = np.isin(y_let_te, ["C", "A", "T"])
        char_cat_acc = accuracy_score(y_let_te[cat_mask], char_clf.predict(F_let_te[cat_mask]))
        print(f"Char model retrained in {char_fit_t:.1f}s | Digits={char_digit_acc:.2%} | EMNIST Letters={char_letter_acc:.2%} | EMNIST C/A/T={char_cat_acc:.2%}")
        out_path = HERE / ("char_model_emnist.joblib" if "--candidate" in sys.argv else "char_model.joblib")
        dump(char_clf, out_path)
        print("Saved:", out_path)
        if "--candidate" not in sys.argv:
            meta = json.loads((HERE / "model_meta.json").read_text(encoding="utf-8"))
            meta["char_model"] = {
                "classes": [str(c) for c in char_clf.classes_],
                "train_samples": int(len(X_char_tr)),
                "letter_source": letter_src,
                "mnist_digit_accuracy": round(char_digit_acc * 100, 2),
                "letter_test_accuracy": round(char_letter_acc * 100, 2),
                "cat_letter_accuracy": round(char_cat_acc * 100, 2),
                "train_time_s": round(char_fit_t, 2),
            }
            (HERE / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        main()
