#!/usr/bin/env bash
set -euo pipefail

# Pemakaian: bash infra/setup_aws_s3.sh <nama-bucket-unik> [region]
BUCKET_NAME="${1:?Harap berikan nama S3 bucket yang unik secara global}"
REGION="${2:-us-east-1}"

echo "1. Membuat S3 bucket s3://${BUCKET_NAME} di ${REGION}..."
if [ "${REGION}" = "us-east-1" ]; then
  aws s3api create-bucket --bucket "${BUCKET_NAME}" --region "${REGION}"
else
  aws s3api create-bucket --bucket "${BUCKET_NAME}" --region "${REGION}" \
    --create-bucket-configuration LocationConstraint="${REGION}"
fi

echo "2. Memblokir seluruh akses publik..."
aws s3api put-public-access-block \
  --bucket "${BUCKET_NAME}" \
  --public-access-block-configuration \
  "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true"

echo "3. Membuat folder prefix: raw/, processed/, models/, quarantine/, monitoring/..."
for prefix in raw/ processed/ models/ quarantine/ monitoring/; do
  aws s3api put-object --bucket "${BUCKET_NAME}" --key "${prefix}" --region "${REGION}"
done

echo "4. Mengaktifkan lifecycle rule (hapus otomatis quarantine/ & monitoring/ > 30 hari)..."
aws s3api put-bucket-lifecycle-configuration \
  --bucket "${BUCKET_NAME}" \
  --lifecycle-configuration '{
    "Rules": [
      {
        "ID": "ExpireQuarantine30d",
        "Status": "Enabled",
        "Filter": { "Prefix": "quarantine/" },
        "Expiration": { "Days": 30 }
      },
      {
        "ID": "ExpireMonitoring30d",
        "Status": "Enabled",
        "Filter": { "Prefix": "monitoring/" },
        "Expiration": { "Days": 30 }
      }
    ]
  }'

echo "Selesai! Bucket s3://${BUCKET_NAME} siap digunakan."
