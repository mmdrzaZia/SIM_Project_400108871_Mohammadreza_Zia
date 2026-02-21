# SIM Project (DES) — Mohammadreza Zia (400108871)

## مشخصات
- نام: Mohammadreza Zia
- شماره دانشجویی: 400108871
- Dataset: `data/DS01.csv` (ستون مورد انتظار: `Interarrival_Time`)
- اجرای اصلی: `python -m src.main_8871`

---

## ساختار پروژه
```
SIM_Project_400108871_Mohammadreza_Zia/
├─ README.md
├─ requirements.txt
├─ config.json
├─ data/
│  └─ DS01.csv
├─ src/
│  ├─ __init__.py
│  ├─ rng_8871.py
│  ├─ distributions_8871.py
│  ├─ simulator_8871.py
│  ├─ statistics_8871.py
│  └─ main_8871.py
├─ tests/
│  ├─ test_rng.py
│  └─ test_simulator.py
└─ results/
   ├─ trace.csv
   ├─ statistics.csv
   ├─ dataset_stats.csv
   ├─ fit_table.csv
   └─ figures/ (نمودارها)
```

---

## نصب و راه‌اندازی
### پیش‌نیاز
Python 3.10+ پیشنهاد می‌شود.

### نصب وابستگی‌ها
در ریشه پروژه اجرا کنید:
```bash
pip install -r requirements.txt
```

---

## اجرا
1) مطمئن شوید دیتاست در مسیر زیر قرار دارد:
```
data/DS01.csv
```

2) اجرای پروژه:
```bash
python -m src.main_8871
```

خروجی‌ها در پوشه `results/` ذخیره می‌شوند.

---

## فایل تنظیمات `config.json`
این فایل پارامترهای شبیه‌سازی و تحلیل را تعیین می‌کند، از جمله:
- `dataset_id`, `dataset_path`
- `student_id`
- `n_servers`
- `policies` (مثلاً `central` و `per_server_rr`)
- `t_end`, `replications`
- `trace_limit` (حداقل 350 رویداد برای Trace)
- `service_scale`
- `warmup` (پارامترهای حذف warm-up)
- `batch_means` (اندازه batch)
- `sla_threshold`
- `base_seed`

### تکرارپذیری (Seeds)
برای هر replication از الگوی زیر استفاده می‌شود:
- `seed_arr = base_seed + 1000*r + 1`
- `seed_srv = base_seed + 1000*r + 2`

---

## خروجی‌های اصلی
### 1) Trace — `results/trace.csv`
حداقل 350 رویداد اول شبیه‌سازی با ستون‌های:
- `student_id`, `time`, `event`, `job_id`, `server_id`
- `queue_len`, `busy_servers`, `failed_servers`, `FEL_size`

### 2) آمار شبیه‌سازی — `results/statistics.csv`
برای هر `rep` و هر `policy`:
- `completed`
- `mean_wait`, `mean_response`
- `p95_response`, `p99_response`
- `util_avg`
- CI با Batch Means: `bm_half_width`, `bm_batches`, `bm_batch_size`
- `k0_removed` (تعداد مشاهدات حذف‌شده در warm-up)

### 3) تحلیل دیتاست و برازش توزیع
- `results/dataset_stats.csv`
- `results/fit_table.csv`
- نمودارها در `results/figures/` مانند:
  - `hist_interarrival.png`, `ecdf_interarrival.png`, `qq_plot_best.png`

---

## خروجی‌های تکمیلی (در صورت فعال بودن در کد)
ممکن است فایل‌های تکمیلی زیر نیز تولید شوند (برای تحلیل‌های پیشرفته‌تر):
- `experiment_crn.csv`, `antithetic_summary.csv`
- `paired_ttest_mean_response.csv`, `paired_differences_mean_response.csv`
- `policy_ci_mean_response.csv`, `batch_size_eval.csv`
- `run_length_suggestion.csv`, `run_length_choice.csv`
- `mm1_run.csv`, `mm1_compare.csv`, `mm1_cases.csv`, `mm1_degenerate.csv`
- `sensitivity_servers.csv`, `sensitivity_rho.csv`
- `time_binned_all.csv`, `time_binned_departure.csv` و نمودارهای مربوطه
- `cost_summary.csv` و نمودار مربوطه

---

## نکته درباره تفاوت‌های احتمالی نمودارها
در سیستم‌های شبیه‌سازی تصادفی، تغییرات جزئی در روش تجمیع/رسم (مثل binning) یا پارامترهای رسم می‌تواند ظاهر نمودارها را تغییر دهد. در این پروژه، نتایج با استفاده از `config.json` و الگوی seed ثابت قابل تکرار هستند.

---

## اجرای تست‌ها
در ریشه پروژه:
```bash
python -m tests.test_rng
python -m tests.test_simulator
```

---

## فایل‌های لاگ خطا
اگر بخشی از خروجی‌های تکمیلی با خطا مواجه شود، پیام خطا در این فایل‌ها ثبت می‌شود:
- `results/extra_outputs_error.txt`
- `results/notebook_style_exports_error.txt`
- `results/extra_plot_error.txt`
