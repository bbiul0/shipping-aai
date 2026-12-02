# Panduan Setup AWS & Biaya Hemat (MLOps/Cloud Lead - Evelyn)

Panduan ini khusus untuk akun **AWS Academy Learner Lab** (budget $\le \$49$).

## 1. Tempat Memasukkan Kredensial & Konfigurasi Anda

| Data yang Anda Punya | Lokasi Penyimpanan | Commit ke Git? |
|---|---|---|
| **AWS details > AWS CLI** (`aws_access_key_id`, `aws_secret_access_key`, `aws_session_token`) | `~/.aws/credentials` (Windows: `C:\Users\<username>\.aws\credentials`) | **JANGAN PERNAH** |
| **Region AWS** (`us-east-1`) | `~/.aws/config` dan `.env` (`AWS_REGION`) | `.env` di-ignore Git |
| **Nama S3 Bucket** yang sudah Anda buat | `.env` (`S3_BUCKET=...`) | **JANGAN** |
| **ARN `LabRole`** dari IAM Roles | `.env` (`SAGEMAKER_ROLE_ARN=...`) | **JANGAN** |
| **Account ID** (12 digit di dalam ARN `LabRole`) | `.env` (`AWS_ACCOUNT_ID=...`) | **JANGAN** |

### A. Simpan Kredensial CLI (`AWS details > AWS CLI`)
Salin blok `[default]` dari **AWS Academy > AWS Details > AWS CLI > Show**, lalu tempel ke:
- **Windows:** `C:\Users\<username>\.aws\credentials`
- **Linux/macOS:** `~/.aws/credentials`

Contoh isi `~/.aws/credentials`:
```ini
[default]
aws_access_key_id=ASIA...
aws_secret_access_key=...
aws_session_token=...
```
Dan isi `~/.aws/config`:
```ini
[default]
region=us-east-1
output=json
```
> **Catatan AWS Academy:** Setiap kali sesi Lab di-*restart* (~4 jam), nilai `aws_access_key_id`, `aws_secret_access_key`, dan `aws_session_token` berubah. Tempel ulang blok terbaru ke `~/.aws/credentials`.

### B. Isi File Lokal `.env`
Salin `.env.example` menjadi `.env` (file `.env` sudah masuk `.gitignore`):
```ini
AWS_REGION=us-east-1
AWS_ACCOUNT_ID=123456789012        # 12 digit dari ARN LabRole Anda
S3_BUCKET=nama-bucket-s3-anda
SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789012:role/LabRole
SNS_ALERT_TOPIC_ARN=arn:aws:sns:us-east-1:123456789012:dataco-mlops-alerts
MODEL_PACKAGE_GROUP=dataco-shipping-eta
MIN_MAE_IMPROVEMENT=0.02
MLFLOW_TRACKING_URI=file:./mlruns
```
> **Catatan IAM Policy:** Di AWS Academy Learner Lab, Anda tidak dapat membuat IAM Role baru—gunakan **`LabRole`** yang sudah tersedia. Template `infra/iam_least_privilege_policy.json` disediakan sebagai acuan *least-privilege* untuk akun AWS non-Lab / dokumentasi arsitektur.

## 2. Verifikasi S3 Prefix & Dry-Run ($0)

Pastikan prefix di bucket S3 Anda sudah ada (`raw/`, `processed/`, `models/`, `quarantine/`, `monitoring/`). Jika belum:
```bash
bash infra/setup_aws_s3.sh <nama-bucket-anda> us-east-1
```
Atau buat prefix melalui AWS Console S3 di dalam bucket Anda.

Untuk mengecek payload SageMaker Training Job tanpa biaya (`$0`):
```bash
python infra/launch_sagemaker_job.py --dry-run
```

## 3. GitHub Actions Secrets & Variables (Untuk Tahap CD T5)
Di repository GitHub **Settings > Secrets and variables > Actions**:
- **Secrets:**
  - `AWS_OIDC_ROLE_ARN`: ARN IAM Role OIDC (jika tersedia di akun AWS; di AWS Academy Lab tanpa OIDC, `ENABLE_AWS_CD` dibiarkan `false` sehingga CI tetap jalan gratis).
  - `STEP_FUNCTIONS_ARN`: ARN state machine Step Functions.
- **Variables:**
  - `AWS_REGION`: `us-east-1`
  - `ENABLE_AWS_CD`: `false` (ubah ke `true` hanya saat demo/CD siap)
  - `AUTO_TRIGGER_SFN`: `false`

## 4. Tips Hemat Biaya (<= $49) & Teardown Setelah Demo
- Selalu uji lokal dulu (`pytest`, `make train-local`, `--dry-run`).
- Jangan biarkan SageMaker Real-Time Endpoint menyala berhari-hari (gunakan FastAPI di Docker lokal / ECS singkat saat demo, atau matikan endpoint segera setelah demo).
- Training Job memakai `EnableManagedSpotTraining: True` dan `MaxRuntimeInSeconds: 600` (10 menit).
- Setelah demo selesai: hapus SageMaker Endpoint/Model (jika dibuat), hapus image ECR yang tidak terpakai, dan kosongkan prefix `models/` atau `monitoring/` yang besar di S3.
