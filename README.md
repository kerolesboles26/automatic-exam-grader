# Exam Grader — Automated Grading & Live Excel Sync (Pattern Recognition Project)

An automated exam sheet grading system built with OpenCV, HOG features, scikit-learn, and Streamlit. It reads the alphanumeric **Student Code** (`CA...`, 9–11 characters) and **four grade sections** (Oral, Practical, Midterm, Year Work) from the approved new exam sheet, validates matches against the official Excel roster, and updates the student's row directly inside the official Excel workbook.

---

## Active Project Files & Models

| File | Role |
|---|---|
| `app.py` | Streamlit dashboard (`layout="new"`): camera/batch upload, collision-aware Student Code validation, independent 4-grade validation, verification-based green/red preview annotations, live Excel sync, and 9-algorithm benchmark tab |
| `exam_reader.py` | Image processing & OCR core: corner-marker detection, homography rectification, curved-row box snapping, shadow-invariant ink extraction (`MORPH_CLOSE` + Weber contrast), MNIST/EMNIST-compatible normalization, HOG features, `top_k` predictions, and verification-based `annotate_sheet()` |
| `verify.py` | Per-box verification and color status |
| `excel_sync.py` | Official Excel parser & atomic live updater: matches strictly by normalized Student Code, rejects unknown or duplicate roster codes, updates only the 4 grade cells, preserves original student code casing/names/formatting/merges, creates a one-time `.bak` backup, skips identical duplicate writes, and verifies saved values on disk |
| `classifiers.py` | Custom `GaussianBayesClassifier` (full per-class covariance MAP Bayes model in PCA space) |
| `train_model.py` | Training & comparison pipeline for 9 ML algorithms (8 supervised + 1 unsupervised clustering) and the 36-class alphanumeric character model |
| **`digit_model.joblib`** | **Active digit model** (`SVM` — Calibrated RBF SVC, `97.95%` MNIST test accuracy) used for the 4 grade fields (`0–9`) |
| **`char_model.joblib`** | **Active Student Code model** (`MLPClassifier`, **36 case-insensitive classes: `0–9` and `A–Z`** trained on MNIST + EMNIST Letters + multi-font fallback). Does *not* distinguish uppercase vs lowercase as separate classes; original casing displayed after matching comes verbatim from Excel's `raw_code` |
| `model_comparison.csv` | Full benchmark metrics across all 9 algorithms |
| `model_meta.json` | Training protocol metadata, selected model, and character model evaluation metrics |
| `exam_header.png` | Approved printable new exam sheet PNG (`1536 × 1024`) |
| `WhatsApp Image 2026-12-15 at 2.22.44 PM.jpeg` | Approved reference exam sheet image |
| `Pattern Recognition-نتائج.xlsx` | Official course Excel workbook (407 students, header row 2, codes `ca...` / `Ca...`) |
| `MNIST_Data/` & `EMNIST_Data/` | Local datasets required to reproduce `python train_model.py` |
| `requirements.txt` | Python package dependencies |

---

## Installation & Execution

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Important Operational Notes
- Close `Pattern Recognition-نتائج.xlsx` in Microsoft Excel before scanning so live in-place updates do not hit `PermissionError`.
- Workflow: **Scan Sheet → Read Code & 4 Grades → Verify Uniqueness/Collisions & Ranges → Auto-Update Original Excel**.
- Preview colors: **green** = both models agree and the reading is clear; **yellow** = needs review; **red** = unread ink or invalid / out-of-range grade. Any note blocks auto-update.
- Code boxes 1–2 are read as letters, other boxes as digits (last filled box may be `T`). A decimal point goes in its own box.
- After review, use the approve button in the results tab to save to Excel. An optional sidebar checkbox requires approval for every sheet.
- `normalize_code()` is used strictly for internal matching; Excel cells for Student Code, Name, and all non-grade columns are never modified.
- `char_model.joblib` uses **36 merged classes (`0–9`, `A–Z`)** because EMNIST Letters merges uppercase and lowercase labels. It does not independently distinguish `a` vs `A` or `c` vs `C`.

### Retraining (Optional)

```bash
python train_model.py
```
