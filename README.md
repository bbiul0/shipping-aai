# Estimasi Durasi Pengiriman Paket dengan Pipeline MLOps Otomatis

Proyek Applied AI (Kelompok D) untuk memprediksi `days_for_shipping_real` (0–6 hari) pada dataset **DataCo Smart Supply Chain** (65.752 pesanan unik, `2015-01` s/d `2018-01`).

## Status & Pembagian Tugas
- **Data Lead (Tiffany):** T1 EDA (`scripts/eda.py`), T2 ETL + Pandera (`src/data/`), T3 Feature Engineering (`src/features/build_features.py`). Detail kontrak data ada di [README_data.md](README_data.md).
- **MLOps/Cloud Lead (Evelyn):** Setup repo, AWS (S3, IAM, SNS), Step Functions (`infra/step_functions_pipeline.asl.json`), SageMaker Job (`infra/launch_sagemaker_job.py`), GitHub Actions (`.github/workflows/ci.yml`).
- **ML Lead (Jason):** Modeling lengkap + tuning + MLflow (`src/models/`), Champion/Challenger, FastAPI (`src/api/`).

## Konvensi Branch Git (3 Orang)
- `main`: branch stabil siap demo (hanya terima PR dari `dev` setelah CI lulus).
- `dev`: branch integrasi tim.
- `feat/data`: branch Tiffany (`src/data/`, `src/features/`, `scripts/`).
- `feat/model`: branch Jason (`src/models/`, `src/api/`).
- `feat/mlops`: branch Evelyn (`infra/`, `.github/`, `Dockerfile`, `Makefile`, `src/pipeline/`).

## Quickstart Lokal
```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v tests/
python infra/launch_sagemaker_job.py --dry-run
```

## Setup AWS (Untuk Evelyn / MLOps Lead)
Panduan penempatan nama S3 bucket, `LabRole` ARN, kredensial `AWS details > AWS CLI`, serta tips hemat biaya AWS Lab tersedia di [infra/README_aws.md](infra/README_aws.md).
