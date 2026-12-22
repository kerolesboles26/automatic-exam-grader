"""
app.py — داشبورد رصد الدرجات بالكاميرا (تحديث تلقائي مباشر لملف الإكسل الرسمي)
تشغيل:  streamlit run app.py
"""
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import exam_reader as er
import excel_sync as es
from verify import verify

HERE = Path(__file__).parent
DEFAULT_OFFICIAL_XLSX = HERE / "Pattern Recognition-نتائج.xlsx"
LAYOUT_MODE = "new"
DEFAULT_MIN_CONF = 0.65         # حد الوضوح الأساسي لخانات الدرجات والكود غير الموثق

FIELD_AR_NEW = {
    "student_code": "كود الطالب",
    "oral": "الشفوي",
    "practical": "العملي",
    "midterm": "الميدتيرم",
    "year_work": "أعمال السنة",
}

st.set_page_config(page_title="رصد الدرجات بالكاميرا", page_icon="📝", layout="wide")
st.markdown(
    """<style>
[data-testid="stMarkdownContainer"], h1, h2, h3, label, [data-testid="stMetric"] {direction: rtl; text-align: right;}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    def _try_load(path):
        try:
            return joblib.load(path)
        except Exception:
            return None

    return _try_load(HERE / "digit_model.joblib"), _try_load(HERE / "char_model.joblib")


def load_meta_and_comparison():
    meta_path = HERE / "model_meta.json"
    cmp_path = HERE / "model_comparison.csv"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    df_cmp = pd.read_csv(cmp_path) if cmp_path.exists() else None
    return meta, df_cmp


def parse_num(v):
    if v is None:
        return None
    s = str(v).strip().replace("٫", ".").replace(",", ".")
    if not s or s in ("--", "None", "nan"):
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x if np.isfinite(x) else None


def fmt_num(v):
    return f"{float(v):g}"


def load_simple_roster(raw_bytes, filename):
    buf = io.BytesIO(raw_bytes)
    df = pd.read_csv(buf) if filename.lower().endswith(".csv") else pd.read_excel(buf)
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError("الكشف لازم يحتوي على عمودين على الأقل")
    code_col = (
        next((c for c in cols if any(k in str(c).lower() for k in ("كود", "code", "جلوس", "seat"))), None)
        or next((c for c in cols if any(k in str(c).lower() for k in ("id", "رقم", "no", "num"))), None)
        or max(cols, key=lambda c: pd.to_numeric(df[c], errors="coerce").notna().mean())
    )
    name_col = next((c for c in cols if c != code_col and any(k in str(c).lower() for k in ("اسم", "name"))), None)
    name_col = name_col or next(c for c in cols if c != code_col)
    roster = {}
    for s, n in zip(df[code_col], df[name_col]):
        norm_k = es.normalize_code(s)
        if not norm_k:
            continue
        roster[norm_k] = {
            "raw_code": str(s).strip(),
            "name": "" if pd.isna(n) else str(n).strip(),
        }
    return roster


# ---------------- الحالة ----------------
ss = st.session_state
ss.setdefault("records", [])
ss.setdefault("seen", set())
ss.setdefault("rejected", {})
ss.setdefault("eval_sig", None)
ss.setdefault("editor_ver", 0)

digit_model, char_model = load_models()
meta, df_cmp = load_meta_and_comparison()
layout_mode = LAYOUT_MODE

# ---------------- الشريط الجانبي ----------------
with st.sidebar:
    st.header("⚙️ الإعدادات")

    use_default_official = False
    if DEFAULT_OFFICIAL_XLSX.exists():
        use_default_official = st.checkbox(
            f"استخدام وتحديث ملف الدكتور الرسمي تلقائيًا ({DEFAULT_OFFICIAL_XLSX.name})",
            value=True,
        )

    roster_file = st.file_uploader(
        "أو ارفع ملف كشف آخر للمراجعة فقط (Excel أو CSV)",
        type=["xlsx", "xls", "csv"],
    )

    official_info = None
    official_excel_path = None
    fallback_roster = {}
    try:
        if roster_file is not None:
            raw_bytes = roster_file.getvalue()
            if roster_file.name.lower().endswith(".csv"):
                fallback_roster = load_simple_roster(raw_bytes, roster_file.name)
                st.success(f"تم تحميل الكشف ({len(fallback_roster)} طالب)")
            else:
                info = es.inspect_official_workbook(raw_bytes)
                if info["is_official"]:
                    official_info = info
                else:
                    fallback_roster = load_simple_roster(raw_bytes, roster_file.name)
                    st.success(f"تم تحميل الكشف ({len(fallback_roster)} طالب)")
        elif use_default_official and DEFAULT_OFFICIAL_XLSX.exists():
            official_excel_path = DEFAULT_OFFICIAL_XLSX
            official_info = es.inspect_official_workbook(official_excel_path)
    except Exception as e:
        st.error(f"تعذر قراءة ملف الإكسل: {e}")

    if official_info is not None:
        st.success(
            f"الكشف الرسمي جاهز: {len(official_info['students'])} طالب "
            f"(صف العناوين {official_info['header_row']})"
        )
        max_txt = " | ".join(
            f"{es.GRADE_LABELS_AR[g]}: {fmt_num(official_info['grade_max'][g])}"
            for g in es.GRADE_FIELDS
        )
        st.caption(f"الحد الأقصى للدرجات: {max_txt}")
        if official_excel_path is not None:
            st.info(f"التحديث التلقائي المباشر مفعّل على الملف الأصلي: `{official_excel_path.name}`")

    threshold = st.slider("حساسية مراجعة الخانات غير الواضحة", 0.50, 0.95, DEFAULT_MIN_CONF, 0.01)

    confirm_first = st.checkbox("أكّد اسم الطالب قبل الحفظ في Excel", value=False)

    st.divider()
    st.subheader("🖨️ ورقة الامتحان للطباعة")
    if er.NEW_SHEET_IMAGE.exists():
        png_buf = io.BytesIO()
        er.make_new_template(png_buf)
        st.download_button(
            "تحميل الورقة الجديدة المعتمدة (PNG)",
            png_buf.getvalue(),
            "exam_header.png",
            "image/png",
            help="التصميم الجديد المعتمد كما هو دون أي تعديل",
        )
    else:
        st.warning("صورة التصميم الجديد غير موجودة في المجلد.")

    st.divider()
    if st.button("🗑️ مسح سجل الجلسة", width="stretch"):
        ss.records, ss.seen, ss.rejected = [], set(), {}
        ss.editor_ver += 1
        st.rerun()

roster_keys = tuple(sorted(official_info["students"].keys())) if official_info else tuple(sorted(fallback_roster.keys()))
eval_sig = (threshold, layout_mode, roster_keys)
if ss.eval_sig != eval_sig:
    ss.rejected = {}
    ss.eval_sig = eval_sig

st.title("📝 رصد الدرجات تلقائيًا")
st.caption("تصوير الورقة ← قراءة البيانات ← التحقق ← تحديث Excel تلقائيًا")
if digit_model is None:
    st.error("موديل الأرقام غير موجود (`digit_model.joblib`). شغّل أولاً: `python train_model.py`")
    st.stop()
if char_model is None:
    st.warning("موديل الحروف والأرقام (`char_model.joblib`) غير موجود؛ سيتم الاعتماد على موديل الأرقام فقط. شغّل `python train_model.py`.")


def _lookup_student(norm_code):
    if not norm_code:
        return None
    if official_info is not None:
        return official_info["students"].get(norm_code)
    if fallback_roster:
        return fallback_roster.get(norm_code)
    return None


def _get_roster_maps():
    if official_info is not None:
        return official_info["students"], set(official_info.get("duplicate_roster_codes", ()))
    if fallback_roster:
        return fallback_roster, set()
    return {}, set()


def _verify(rec):
    roster, dups = _get_roster_maps()
    grade_max = official_info["grade_max"] if official_info else {f: 10.0 for f in es.GRADE_FIELDS}
    return verify(rec, roster, dups, grade_max, threshold)


def evaluate_new_record(r, code_count):
    norm_code = es.normalize_code(r.get("student_code"))
    stu = _lookup_student(norm_code)
    name = stu["name"] if stu else None
    if not r["ok"] and not r["edited"]:
        return norm_code, name, [r["error"]]
    notes = _verify(r)[1]
    if norm_code and code_count[norm_code] > 1:
        notes.append("كود الطالب مكرر في الأوراق المصوّرة")
    return norm_code, name, notes


def save_reviewed(rec, code_count):
    """حفظ بعد مراجعة المستخدم. شروط المطابقة والنطاق ما زالت إلزامية."""
    norm_code = es.normalize_code(rec.get("student_code"))
    if code_count[norm_code] > 1:
        return {"ok": False, "status": "blocked", "message": "كود الطالب مكرر في الأوراق المصوّرة"}
    grades = {f: parse_num(rec.get(f)) for f in es.GRADE_FIELDS}
    return es.update_official_student_live(official_excel_path, norm_code, grades)


def add_photo(data: bytes):
    global official_info
    h = hashlib.md5(data).hexdigest()
    if h in ss.seen or h in ss.rejected:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None

    r = er.read_sheet(img, digit_model, layout=layout_mode, char_model=char_model)
    rec = {
        "hash": h,
        "ok": r["ok"],
        "layout": layout_mode,
        "error": r.get("error"),
        "edited": set(),
        "sync_status": None,
        "sync_msg": None,
    }

    for f in ("student_code",) + es.GRADE_FIELDS:
        rec[f], rec[f + "_conf"] = r.get(f), r.get(f + "_conf")
    rec["digits_meta"] = [
        {
            "field": d.get("field"),
            "part": d.get("part", "int"),
            "box": d.get("box", 0),
            "label": d.get("label", d.get("digit")),
            "conf": d.get("conf"),
            "alt_label": d.get("alt_label"),
            "alt_conf": d.get("alt_conf"),
            "margin": d.get("margin"),
            "top_k": d.get("top_k"),
            "agree": d.get("agree"),
            "other_label": d.get("other_label"),
        }
        for d in r.get("digits", [])
    ]
    rec["marks"] = r.get("marks", [])
    if rec["student_code"]:
        rec["student_code"] = str(rec["student_code"]).strip()

    code_count = Counter(
        es.normalize_code(x.get("student_code"))
        for x in ss.records
        if es.normalize_code(x.get("student_code"))
    )
    rec_norm = es.normalize_code(rec.get("student_code"))
    if rec_norm:
        code_count[rec_norm] += 1

    norm_code, name, notes = evaluate_new_record(rec, code_count)
    matched_stu = _lookup_student(norm_code)
    display_code = matched_stu["raw_code"] if matched_stu else rec.get("student_code")
    if matched_stu:
        rec["student_code"] = matched_stu["raw_code"]

    # المعاينة تعرض ما قرأه الموديل فعلًا، بدون استبداله بحروف الإكسل
    preview = er.annotate_sheet(r, threshold, box_status=_verify(rec)[0]) if r["ok"] else img
    rec["image"] = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()

    can_write = rec["ok"] and not notes and official_excel_path is not None
    if can_write and not confirm_first:
        sync_res = save_reviewed(rec, code_count)
        rec["sync_status"] = sync_res["status"]
        rec["sync_msg"] = sync_res["message"]
        if sync_res["ok"] and sync_res["status"] == "updated":
            official_info = es.inspect_official_workbook(official_excel_path)
    elif rec["ok"]:
        rec["sync_status"] = "blocked"
        rec["sync_msg"] = "؛ ".join(notes) or "في انتظار تأكيدك من تبويب النتائج"

    item = {
        "accepted": (not notes) and (rec["sync_status"] == "updated"),
        "rec": rec,
        "code": display_code,
        "name": name,
        "notes": notes,
    }

    if rec["ok"]:
        ss.seen.add(h)
        ss.records.append(rec)
        item["row_num"] = len(ss.records)
    else:
        ss.rejected[h] = item
    return item


# ---------------- التبويبات ----------------
tab_cam, tab_table, tab_cmp = st.tabs([
    "📷 صوّر / ارفع الأوراق",
    "📋 النتائج وحالة التحديث التلقائي",
    "📊 مقارنة الخوارزميات والنماذج",
])

with tab_cam:
    c1, c2 = st.columns(2)
    with c1:
        shot = st.camera_input("صوّر الورقة بالكاميرا (العلامات الأربع لازم تكون ظاهرة)", key=f"cam_{ss.editor_ver}")
    with c2:
        uploads = st.file_uploader(
            "أو ارفع صورة / مجموعة صور للورق",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key=f"up_{ss.editor_ver}",
        )

    new_items = []
    for f in ([shot] if shot else []) + (uploads or []):
        res = add_photo(f.getvalue())
        if res:
            new_items.append(res)

    if new_items:
        updated_items = [x for x in new_items if x["rec"].get("sync_status") == "updated"]
        skipped_dup = [x for x in new_items if x["rec"].get("sync_status") == "duplicate_skipped"]
        rejected = [x for x in new_items if not x["rec"]["ok"]]
        warned = [
            x for x in new_items
            if x["rec"]["ok"] and x["rec"].get("sync_status") not in ("updated", "duplicate_skipped")
        ]

        if len(new_items) > 1:
            st.info(
                f"تم تحديث {len(updated_items)} طالب تلقائيًا في Excel | "
                f"توقف {len(warned) + len(skipped_dup)} للمراجعة/منع التكرار | رُفض {len(rejected)}"
            )
        for x in rejected:
            st.error(f"❌ لم تُضَف: {'، '.join(x['notes'])}")
        for x in skipped_dup:
            st.warning(f"⏭️ ورقة رقم {x['row_num']}: {x['rec']['sync_msg']}")
        for x in warned:
            r = x["rec"]
            err = r.get("sync_msg") or "، ".join(x["notes"])
            if r.get("sync_status") in ("permission_error", "error"):
                st.error(f"❌ ورقة رقم {x['row_num']}: {err}")
            else:
                st.warning(
                    f"⚠️ ورقة رقم {x['row_num']} توقفت عن التحديث التلقائي للمراجعة ({err}) — "
                    f"كود الطالب: **{x['code'] or r.get('student_code') or '--'}** | الاسم: **{x['name'] or '--'}** | "
                    f"الشفوي: **{r.get('oral') or '--'}** | العملي: **{r.get('practical') or '--'}** | "
                    f"الميدتيرم: **{r.get('midterm') or '--'}** | أعمال السنة: **{r.get('year_work') or '--'}**"
                )
        for x in updated_items:
            r = x["rec"]
            st.success(
                f"✅ **ورقة رقم {x['row_num']} — {r['sync_msg']}** | "
                f"الشفوي: **{r.get('oral')}** | العملي: **{r.get('practical')}** | "
                f"الميدتيرم: **{r.get('midterm')}** | أعمال السنة: **{r.get('year_work')}**"
            )

        last_rec = new_items[-1]["rec"]
        cap = "الورقة الجديدة المعتمدة بعد تعديل الميل" if last_rec["ok"] else "الصورة المرفوضة"
        st.image(last_rec["image"], caption=cap, width="stretch")

with tab_table:
    if not ss.records:
        st.info("لا توجد أوراق ممسوحة بعد. صوّر أو ارفع أول ورقة من التبويب الأول.")
    else:
        st.subheader("نتائج الأوراق وحالة التحديث التلقائي لملف Excel الرسمي")
        code_count = Counter(
            es.normalize_code(r.get("student_code"))
            for r in ss.records
            if es.normalize_code(r.get("student_code"))
        )
        rows = []
        updated_cnt = 0
        warn_cnt = 0

        for i, r in enumerate(ss.records, 1):
            norm_code, name, notes = evaluate_new_record(r, code_count)
            matched_stu = _lookup_student(norm_code)
            display_code = matched_stu["raw_code"] if matched_stu else r.get("student_code")
            conf_parts = [
                f"{FIELD_AR_NEW[f]} {round(r[f + '_conf'] * 100)}%"
                for f in ("student_code",) + es.GRADE_FIELDS
                if r.get(f + "_conf") is not None
            ]
            st_code = r.get("sync_status")
            if st_code == "updated":
                excel_state = "✅ تم التحديث التلقائي في الملف الرسمي"
                updated_cnt += 1
            elif st_code == "duplicate_skipped":
                excel_state = "⏭️ مسجل مسبقًا بنفس الدرجات (ممنوع التكرار)"
                warn_cnt += 1
            else:
                excel_state = "⚠️ لم يُحدَّث (" + ("، ".join(notes) if notes else (r.get("sync_msg") or "يتطلب مراجعة")) + ")"
                warn_cnt += 1

            rows.append({
                "م": i,
                "كود الطالب": display_code or "--",
                "اسم الطالب": name or "--",
                "الشفوي": r.get("oral") or "--",
                "العملي": r.get("practical") or "--",
                "الميدتيرم": r.get("midterm") or "--",
                "أعمال السنة": r.get("year_work") or "--",
                "نسب الثقة": " | ".join(conf_parts) if conf_parts else "--",
                "حالة Excel": excel_state,
            })

        df_new = pd.DataFrame(rows)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("عدد الأوراق", len(df_new))
        m2.metric("تم تحديثها تلقائيًا ✅", updated_cnt)
        m3.metric("متوقفة للمراجعة ⚠️", warn_cnt)
        m4.metric("أكواد مكررة", sum(1 for _, cnt in code_count.items() if cnt > 1))

        st.caption("التحديث يتم تلقائيًا داخل ملف Excel الرسمي بمجرد تطابق الكود وصحة الدرجات ووضوح الخانات. عدّل فقط عند طلب المراجعة.")
        edited_new = st.data_editor(
            df_new,
            key=f"editor_new_{ss.editor_ver}",
            hide_index=True,
            width="stretch",
            disabled=["م", "اسم الطالب", "نسب الثقة", "حالة Excel"],
            column_config={"حالة Excel": st.column_config.TextColumn(width="large")},
        )

        changed = False
        col_map = {
            "student_code": "كود الطالب",
            "oral": "الشفوي",
            "practical": "العملي",
            "midterm": "الميدتيرم",
            "year_work": "أعمال السنة",
        }
        for rec, (_, row) in zip(ss.records, edited_new.iterrows()):
            for f, col in col_map.items():
                v = str(row[col]).strip()
                if v in ("", "--", "None", "nan"):
                    v = None
                elif f == "student_code":
                    pass
                else:
                    v = v.replace("٫", ".").replace(",", ".")
                shown = df_new.loc[df_new["م"] == row["م"], col].iloc[0]
                if str(row[col]).strip() != str(shown):
                    rec[f] = v
                    rec["edited"].add(f)
                    changed = True
        if changed:
            st.rerun()

        if official_excel_path is not None:
            st.subheader("اعتماد ورقة بعد المراجعة")
            n = st.selectbox("رقم الورقة", list(range(1, len(ss.records) + 1)), key="approve_pick")
            rec = ss.records[n - 1]
            stu = _lookup_student(es.normalize_code(rec.get("student_code")))
            st.image(rec["image"], width="stretch")
            st.write(f"الكود: {rec.get('student_code') or '--'} | الاسم: {stu['name'] if stu else 'غير موجود'}")
            st.write(" | ".join(f"{es.GRADE_LABELS_AR[g]}: {rec.get(g) or '--'}" for g in es.GRADE_FIELDS))
            if st.button("✅ راجعت الورقة، احفظ في Excel", disabled=stu is None):
                res = save_reviewed(rec, code_count)
                rec["sync_status"], rec["sync_msg"] = res["status"], res["message"]
                if res["ok"]:
                    st.rerun()
                st.error(res["message"])

        with st.expander("🔍 معاينة صور الأوراق وحذف ورقة"):
            pick = st.selectbox("اختر رقم الورقة (حسب ترتيب المسح)", list(range(1, len(ss.records) + 1)), index=len(ss.records) - 1)
            sel_rec = ss.records[pick - 1]
            st.image(sel_rec["image"], width="stretch")
            if st.button(f"حذف ورقة رقم {pick}"):
                removed = ss.records.pop(pick - 1)
                if removed.get("hash"):
                    ss.seen.discard(removed["hash"])
                ss.editor_ver += 1
                st.rerun()

with tab_cmp:
    st.subheader("مقارنة الخوارزميات الـ 9 (التصنيف الخاضع للإشراف مقابل التجميع)")
    if df_cmp is None:
        st.info("ملف `model_comparison.csv` غير موجود. شغّل `python train_model.py` لإنشائه.")
    else:
        if meta:
            st.success(
                f"🏆 **أفضل مصنف مختار للأرقام:** `{meta.get('selected_digit_model')}` "
                f"— معيار الاختيار: `{meta.get('selection_criterion')}`"
            )
            bp = meta.get("benchmark_protocol", {})
            st.caption(
                f"بروتوكول التقييم الموحد لجميع المصنفات الخاضعة للإشراف: "
                f"تدريب = {bp.get('train_samples', '--')} عينة | "
                f"اختبار قياسي = {bp.get('test_samples', '--')} | "
                f"اختبار معزز (Augmented) = {bp.get('augmented_test_samples', '--')}"
            )

        sup_df = df_cmp[df_cmp["Type"] == "Supervised"].copy()
        sup_df = sup_df.sort_values(by=["Selection_Score", "F1_Score"], ascending=False).reset_index(drop=True)
        sup_df.insert(0, "الترتيب", range(1, len(sup_df) + 1))
        st.markdown("#### 1) المصنفات الخاضعة للإشراف (8 مصنفات)")
        st.dataframe(
            sup_df[[
                "الترتيب", "Model", "Accuracy", "Precision", "Recall", "F1_Score",
                "Augmented_Accuracy", "Selection_Score", "Train_Time_s", "Predict_ms_per_sample", "Implementation",
            ]],
            hide_index=True,
            width="stretch",
        )

        unsup_df = df_cmp[df_cmp["Type"] != "Supervised"].copy()
        if not unsup_df.empty:
            st.markdown("#### 2) خوارزمية التجميع غير الخاضعة للإشراف (Clustering)")
            st.info(
                "التجميع (K-Means) خوارزمية غير خاضعة للإشراف تتعلم بدون تصنيفات، "
                "لذا تُقيَّم بمقاييس التجميع (**Silhouette Score** و **Adjusted Rand Index (ARI)** و **NMI**) "
                "ولا تُقارَن كـ Accuracy أو تدخل في ترتيب اختيار المصنف."
            )
            st.dataframe(
                unsup_df[["Model", "Silhouette_Score", "ARI", "NMI", "Train_Time_s", "Predict_ms_per_sample", "Implementation"]],
                hide_index=True,
                width="stretch",
            )

        if meta.get("char_model"):
            cm = meta["char_model"]
            st.markdown("#### 3) نموذج التعرف على الحروف والأرقام لكود الطالب (`char_model.joblib`)")
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("دقة الأرقام (MNIST 0–9)", f"{cm.get('mnist_digit_accuracy')}%")
            c_b.metric("دقة الحروف (A–Z)", f"{cm.get('letter_test_accuracy')}%")
            c_c.metric("دقة حروف الأكواد (C / A / T)", f"{cm.get('cat_letter_accuracy')}%")
            st.caption(
                f"مصدر بيانات الحروف المستخدم في التدريب: `{cm.get('letter_source')}` — "
                "النموذج يحتوي على 36 فئة غير حساسة لحالة الأحرف (0–9 و A–Z مدمجة من EMNIST Letters)، "
                "ولا يميز بين الحرف الكبير والصغير كفئتين منفصلتين؛ الحفاظ على حالة الأحرف عند العرض يأتي من الكشف الرسمي بعد التحقق."
            )