"""verify.py — التحقق من القراءة وتحديد لون كل خانة (ok أخضر / review أصفر / reject أحمر)."""
import numpy as np

import excel_sync as es

FIELD_AR = {"student_code": "كود الطالب", **es.GRADE_LABELS_AR}
AMBIGUITY_MARGIN = 0.12
COLLISION_ALT_PROB = 0.20
_RANK = {"ok": 0, "review": 1, "reject": 2}


def _num(v):
    try:
        x = float(str(v).strip().replace("٫", ".").replace(",", "."))
    except ValueError:
        return None
    return x if np.isfinite(x) else None


def verify(rec, roster, duplicates, grade_max, min_conf):
    """يرجّع (status لكل خانة، قائمة ملاحظات). أي ملاحظة توقف التحديث التلقائي."""
    status, notes = {}, []
    edited = rec.get("edited", set())
    digits = rec.get("digits_meta", [])
    marks = rec.get("marks", [])

    def flag(key, level, why=None):
        if _RANK[level] > _RANK.get(status.get(key, "ok"), 0):
            status[key] = level
        if why:
            f, _, i = key
            notes.append(f"{FIELD_AR[f]} (خانة {i + 1}): {why}")

    # 1) كل خانة لوحدها: اتفاق الموديلين ووضوح القراءة
    for d in digits:
        key = (d["field"], d["part"], d["box"])
        status.setdefault(key, "ok")
        if d["field"] in edited:
            continue
        # أول خانتين ثابتتان (ca): قراءة مطابقة للصيغة لا تحتاج ثقة عالية
        if d["field"] == "student_code" and d["box"] < 2 and d["label"] == "ca"[d["box"]] and d["conf"] >= 0.4:
            continue
        if not d.get("agree", True):
            flag(key, "review", f"الموديلان مختلفان ({d['label']} أو {d.get('other_label')})")
        elif d["conf"] < min_conf or d["margin"] < AMBIGUITY_MARGIN:
            flag(key, "review", f"{d['label']} غير واضحة ({round(d['conf'] * 100)}%)")

    # 2) حبر لم يُقرأ، وخانة فاضية في النص
    for m in marks:
        if m["kind"] == "unknown" and m["field"] not in edited:
            flag((m["field"], "int", m["box"]), "reject", "فيها حبر لم يُقرأ")
    for f in FIELD_AR:
        used = sorted([d["box"] for d in digits if d["field"] == f] + [m["box"] for m in marks if m["field"] == f])
        if used and f not in edited and used[-1] - used[0] + 1 != len(used):
            notes.append(f"{FIELD_AR[f]}: توجد خانة فاضية وسط القيمة")
            for d in digits:
                if d["field"] == f:
                    flag((f, "int", d["box"]), "review")

    # 3) كود الطالب
    code = es.normalize_code(rec.get("student_code"))
    code_boxes = sorted((d for d in digits if d["field"] == "student_code"), key=lambda d: d["box"])
    problem = None
    if not code:
        problem = "كود الطالب غير مقروء"
    elif not code.startswith("CA"):
        problem = "كود الطالب لا يبدأ بـ ca"
    elif code in duplicates:
        problem = "كود الطالب مكرر داخل ملف الإكسل"
    elif code not in roster:
        problem = "كود الطالب غير موجود في الكشف"
    elif "student_code" not in edited and len(code_boxes) == len(code):
        # هل يوجد احتمال بديل معقول يساوي طالبًا آخر؟
        for i, d in enumerate(code_boxes):
            for label, p in d.get("top_k", [])[1:]:
                other = code[:i] + str(label).upper() + code[i + 1:]
                if p >= COLLISION_ALT_PROB and other != code and other in roster:
                    flag((d["field"], d["part"], d["box"]), "review",
                         f"{d['label']} أو {label} (تعارض مع {roster[other]['raw_code']})")
    if problem:
        notes.append(problem)
        if "student_code" not in edited:
            for d in code_boxes:
                flag((d["field"], d["part"], d["box"]), "review")

    # 4) الدرجات الأربع، كل واحدة مستقلة
    for f in es.GRADE_FIELDS:
        raw = str(rec.get(f) or "").strip()
        val = _num(raw) if raw else None
        why, level = None, "reject"
        if not raw:
            why = "فارغة"
        elif val is None or raw.startswith(".") or raw.endswith("."):
            why = f"صيغة غير صحيحة ({raw})"
        elif not 0 <= val <= grade_max[f]:
            why = f"خارج النطاق ({raw})"
        elif len(raw) > 1 and raw[0] == "0" and raw[1] != ".":
            why, level = f"تبدأ بصفر بدون علامة عشرية ({raw})", "review"
        if why:
            notes.append(f"درجة {FIELD_AR[f]} {why}")
            for d in digits:
                if d["field"] == f:
                    flag((f, "int", d["box"]), level)

    return status, list(dict.fromkeys(notes))
