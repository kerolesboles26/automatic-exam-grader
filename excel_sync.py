"""
excel_sync.py — قراءة وتحديث وتصدير ملف الإكسل الرسمي لدرجات الطلاب
----------------------------------------------------------------------
- يتعرف تلقائيًا على صف العناوين وأعمدة كود الطالب واسم الطالب وأعمدة الدرجات الأربع
- يحافظ على جميع الأعمدة والصفوف والدمج والتنسيقات الأصلية كما هي
- يطابق الطلاب حصريًا بكود الطالب (مع توحيد حالة الحروف بدون تعديل الكود المخزن)
- لا يطابق بالاسم أبدًا ولا ينشئ طالبًا جديدًا إذا كان الكود غير موجود
"""
import io
import os
import re
import shutil
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd

GRADE_FIELDS = ("oral", "practical", "midterm", "year_work")
GRADE_LABELS_AR = {
    "oral": "الشفوي",
    "practical": "العملي",
    "midterm": "الميدتيرم",
    "year_work": "أعمال السنة",
}


def normalize_code(val):
    """توحيد كود الطالب للمطابقة فقط (حذف المسافات، توحيد لحروف كبيرة، الحفاظ على الأصفار البادئة)."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "--"):
        return None
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s.upper()


def _extract_max_grade(header_text, default=10.0):
    m = re.search(r"\((\d+(?:\.\d+)?)\)", str(header_text or ""))
    return float(m.group(1)) if m else default


def _match_grade_col(header_text):
    t = str(header_text or "").strip().lower()
    if any(k in t for k in ("شفوي", "شفوى", "oral")):
        return "oral"
    if any(k in t for k in ("عملي", "عملى", "practical")):
        return "practical"
    if any(k in t for k in ("منتصف", "ميدتيرم", "midterm")):
        return "midterm"
    if any(k in t for k in ("أعمال", "اعمال", "year")):
        return "year_work"
    return None


def inspect_official_workbook(source):
    """
    يفحص ملف الإكسل الرسمي (مسار ملف أو bytes) ويرجع بنية الكشف:
      - header_row, code_col, name_col, grade_cols, grade_max
      - students: dict[norm_code] -> {row_idx, raw_code, name, existing_grades}
      - is_official: True إذا احتوى على أعمدة الدرجات الأربع أو أكواد CA
    """
    raw_bytes = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=False)
    ws = wb.active

    # البحث عن صف العناوين في أول 5 صفوف
    header_row = 1
    code_col = None
    name_col = None
    grade_cols = {}
    grade_max = {f: 10.0 for f in GRADE_FIELDS}

    for r in range(1, min(6, ws.max_row + 1)):
        row_vals = [(c, ws.cell(r, c).value) for c in range(1, ws.max_column + 1)]
        c_col = next(
            (c for c, v in row_vals if v and any(k in str(v).lower() for k in ("كود", "code", "جلوس", "seat", "id"))),
            None,
        )
        n_col = next(
            (c for c, v in row_vals if v and c != c_col and any(k in str(v).lower() for k in ("اسم", "name"))),
            None,
        )
        g_map = {}
        for c, v in row_vals:
            gf = _match_grade_col(v)
            if gf and gf not in g_map:
                g_map[gf] = c
        if c_col is not None and (len(g_map) >= 2 or n_col is not None):
            header_row = r
            code_col = c_col
            name_col = n_col
            grade_cols = g_map
            for gf, col_idx in grade_cols.items():
                grade_max[gf] = _extract_max_grade(ws.cell(header_row, col_idx).value, 10.0)
            break

    if code_col is None:
        raise ValueError("تعذر العثور على عمود كود الطالب داخل ملف الإكسل.")

    students = {}
    duplicate_roster_codes = set()
    for r in range(header_row + 1, ws.max_row + 1):
        raw_code = ws.cell(r, code_col).value
        norm_code = normalize_code(raw_code)
        if not norm_code:
            continue
        if norm_code in students:
            duplicate_roster_codes.add(norm_code)
            continue
        name = ""
        if name_col is not None:
            nv = ws.cell(r, name_col).value
            name = "" if nv is None else str(nv).strip()
        existing = {
            gf: ws.cell(r, col_idx).value
            for gf, col_idx in grade_cols.items()
        }
        students[norm_code] = {
            "row_idx": r,
            "raw_code": str(raw_code).strip(),
            "name": name,
            "existing": existing,
        }

    headers = [ws.cell(header_row, c).value for c in range(1, ws.max_column + 1)]
    return {
        "raw_bytes": raw_bytes,
        "sheet_name": ws.title,
        "header_row": header_row,
        "headers": headers,
        "code_col": code_col,
        "name_col": name_col,
        "grade_cols": grade_cols,
        "grade_max": grade_max,
        "students": students,
        "duplicate_roster_codes": sorted(duplicate_roster_codes),
        "is_official": len(grade_cols) == 4,
    }


def export_updated_official_workbook(roster_info, updates_by_code):
    """
    ينسخ ملف الإكسل الرسمي بالكامل ويحدّث أعمدة الدرجات الأربع فقط للطلاب المطابقين بكود الطالب،
    مع الحفاظ التام على جميع الصفوف والأعمدة الأخرى والأكواد الأصلية.
    updates_by_code: dict[norm_code] -> dict[field -> float]
    """
    wb = openpyxl.load_workbook(io.BytesIO(roster_info["raw_bytes"]))
    ws = wb[roster_info["sheet_name"]]
    grade_cols = roster_info["grade_cols"]
    students = roster_info["students"]

    updated_count = 0
    for norm_code, grade_vals in updates_by_code.items():
        stu = students.get(norm_code)
        if stu is None:
            continue  # لا ننشئ طالبًا جديدًا أبدًا إذا لم يكن موجودًا
        r = stu["row_idx"]
        row_touched = False
        for gf, val in grade_vals.items():
            if val is not None and gf in grade_cols:
                ws.cell(r, grade_cols[gf]).value = float(val) if not float(val).is_integer() else int(val)
                row_touched = True
        if row_touched:
            updated_count += 1

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue(), updated_count


def _format_excel_num(val):
    f = float(val)
    return int(f) if f.is_integer() else f


def update_official_student_live(excel_path, norm_code, grade_vals, backup_path=None):
    """
    يحدّث صف الطالب مباشرة داخل ملف الإكسل الرسمي الأصلي بشكل ذري وآمن:
    - ينشئ نسخة احتياطية مرة واحدة قبل أول تحديث (بامتداد .bak بدون إنشاء ملف Excel جديد).
    - يمنع تحديث الطالب مرتين بنفس بيانات الورقة.
    - يتحقق فعليًا من حفظ القيم على القرص قبل إرجاع النتيجة.
    """
    excel_path = Path(excel_path)
    if not excel_path.exists():
        return {"ok": False, "status": "missing_file", "message": f"ملف الإكسل غير موجود: {excel_path.name}"}

    raw_input_code = str(norm_code).strip() if norm_code is not None else ""
    norm_code = normalize_code(norm_code)
    if not norm_code:
        return {"ok": False, "status": "invalid_code", "message": "كود الطالب غير صالح."}

    bak_path = Path(backup_path) if backup_path else excel_path.with_name(excel_path.name + ".bak")
    tmp_path = excel_path.with_name(f".{excel_path.stem}.tmp{excel_path.suffix}")

    try:
        info = inspect_official_workbook(excel_path)
        if not info["is_official"]:
            return {"ok": False, "status": "invalid_workbook", "message": "الملف لا يحتوي على أعمدة الدرجات الأربع المطلوبة."}

        if norm_code in info.get("duplicate_roster_codes", ()):
            return {
                "ok": False,
                "status": "duplicate_roster_code",
                "message": f"كود الطالب {raw_input_code} مكرر داخل ملف الإكسل الرسمي؛ تم إيقاف التحديث لمنع تعديل صف خاطئ.",
            }

        stu = info["students"].get(norm_code)
        if stu is None:
            return {"ok": False, "status": "unknown_student", "message": f"كود الطالب {raw_input_code} غير موجود في الكشف الرسمي."}

        grade_cols = info["grade_cols"]
        grade_max = info["grade_max"]

        normalized_grades = {}
        for gf in GRADE_FIELDS:
            if gf not in grade_vals or grade_vals[gf] is None:
                return {"ok": False, "status": "missing_grade", "message": f"درجة {GRADE_LABELS_AR[gf]} مفقودة."}
            val = float(grade_vals[gf])
            if not (0.0 <= val <= grade_max[gf]):
                return {"ok": False, "status": "out_of_range", "message": f"درجة {GRADE_LABELS_AR[gf]} خارج النطاق (0–{grade_max[gf]:g})."}
            normalized_grades[gf] = _format_excel_num(val)

        # منع تحديث الطالب مرتين بنفس بيانات الورقة
        wb = openpyxl.load_workbook(excel_path)
        ws = wb[info["sheet_name"]]
        r = stu["row_idx"]
        already_same = True
        for gf, new_v in normalized_grades.items():
            cur_v = ws.cell(r, grade_cols[gf]).value
            try:
                if cur_v is None or float(cur_v) != float(new_v):
                    already_same = False
                    break
            except (TypeError, ValueError):
                already_same = False
                break

        if already_same:
            wb.close()
            return {
                "ok": True,
                "status": "duplicate_skipped",
                "row_idx": r,
                "raw_code": stu["raw_code"],
                "name": stu["name"],
                "grades": normalized_grades,
                "message": f"الطالب {stu['name']} ({stu['raw_code']}) مسجل بنفس الدرجات بالفعل؛ تم منع التكرار.",
            }

        # التحقق المبكر من صلاحية الكتابة وعدم فتح الملف في برنامج آخر قبل إنشاء النسخة الاحتياطية
        with open(excel_path, "r+b"):
            pass

        # نسخة احتياطية مرة واحدة قبل أول تحديث فعلي
        if not bak_path.exists():
            shutil.copy2(excel_path, bak_path)

        for gf, new_v in normalized_grades.items():
            ws.cell(r, grade_cols[gf]).value = new_v

        wb.save(tmp_path)
        wb.close()

        # التحقق من سلامة الملف المؤقت ثم استبدال الملف الأصلي ذريًا
        wb_chk = openpyxl.load_workbook(tmp_path)
        ws_chk = wb_chk[info["sheet_name"]]
        for gf, new_v in normalized_grades.items():
            if float(ws_chk.cell(r, grade_cols[gf]).value) != float(new_v):
                wb_chk.close()
                raise IOError("فشل التحقق من الدرجات المكتوبة في الملف المؤقت.")
        wb_chk.close()

        os.replace(tmp_path, excel_path)

        # التحقق الفعلي من الملف الأصلي المحفوظ على القرص بعد الاستبدال
        wb_verify = openpyxl.load_workbook(excel_path)
        ws_verify = wb_verify[info["sheet_name"]]
        for gf, new_v in normalized_grades.items():
            saved_v = ws_verify.cell(r, grade_cols[gf]).value
            if saved_v is None or float(saved_v) != float(new_v):
                wb_verify.close()
                raise IOError("فشل التحقق من الدرجات بعد حفظ الملف الأصلي.")
        wb_verify.close()

        return {
            "ok": True,
            "status": "updated",
            "row_idx": r,
            "raw_code": stu["raw_code"],
            "name": stu["name"],
            "grades": normalized_grades,
            "message": f"تم تحديث وحفظ درجات {stu['name']} ({stu['raw_code']}) في الصف {r} بنجاح.",
        }
    except PermissionError:
        return {
            "ok": False,
            "status": "permission_error",
            "message": "تعذر الكتابة في ملف الإكسل (تأكد من إغلاق الملف في Excel أو توفر صلاحية الكتابة).",
        }
    except Exception as e:
        return {
            "ok": False,
            "status": "error",
            "message": f"فشل تحديث ملف الإكسل بأمان: {e}",
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def export_legacy_workbook(df_scan, df_class):
    """للتوافق الخلفي مع الورقة القديمة."""
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        for sheet, df in (("بترتيب التصوير", df_scan), ("كشف الفصل", df_class)):
            if df is None:
                continue
            df.to_excel(xw, sheet_name=sheet, index=False)
            ws = xw.sheets[sheet]
            ws.sheet_view.rightToLeft = True
            for c in ws[1]:
                c.font = Font(bold=True)
            for col, width in zip("ABCDEF", (6, 14, 32, 10, 8, 45)):
                ws.column_dimensions[col].width = width
            warn = PatternFill("solid", start_color="FFF2CC")
            for row in ws.iter_rows(min_row=2):
                if str(row[-1].value).startswith(("⚠️", "غايب")):
                    for c in row:
                        c.fill = warn
    return out.getvalue()
