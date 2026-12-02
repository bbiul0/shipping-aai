"""Kerangka peluncur SageMaker Training Job (hemat biaya dengan Spot & timeout ketat).

Pemakaian:
  # Cek konfigurasi payload tanpa biaya AWS ($0)
  python infra/launch_sagemaker_job.py --dry-run

  # Jalankan SageMaker Training Job nyata (pastikan .env dan S3 sudah siap)
  python infra/launch_sagemaker_job.py --execute
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime

import boto3
from dotenv import load_dotenv


def build_training_job_config(
    job_name: str,
    role_arn: str,
    training_image: str,
    train_s3_uri: str,
    output_s3_uri: str,
    instance_type: str = "ml.m5.large",
    min_mae_improvement: float = 0.02,
) -> dict:
    """Bangun payload CreateTrainingJob dengan Managed Spot Training & MaxRuntime 10 menit."""
    return {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": training_image,
            "TrainingInputMode": "File",
            # Di custom container, entrypoint bisa membaca /opt/ml/input/data/train
            "ContainerEntrypoint": ["python", "-m", "src.models.train_sagemaker"],
        },
        "HyperParameters": {
            "min_mae_improvement": str(min_mae_improvement),
            "test_fraction": "0.2",
        },
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": train_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {
            "S3OutputPath": output_s3_uri,
        },
        "ResourceConfig": {
            "InstanceCount": 1,
            "InstanceType": instance_type,
            "VolumeSizeInGB": 10,
        },
        # Hemat biaya hingga ~70% untuk AWS Lab $49 + batasi runtime agar tidak kebablasan
        "EnableManagedSpotTraining": True,
        "StoppingCondition": {
            "MaxRuntimeInSeconds": 600,
            "MaxWaitTimeInSeconds": 900,
        },
    }


def _resolve_account_id(role_arn: str | None) -> str:
    """Ambil AWS Account ID dari env atau ekstrak otomatis dari ARN LabRole/IAM Role."""
    env_account = os.getenv("AWS_ACCOUNT_ID", "").strip()
    if env_account and env_account != "123456789012":
        return env_account
    if role_arn and role_arn.startswith("arn:aws:iam::"):
        parts = role_arn.split(":")
        if len(parts) >= 5 and parts[4].isdigit():
            return parts[4]
    return "123456789012"


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Kerangka SageMaker Training Job")
    p.add_argument("--dry-run", action="store_true", help="Cetak payload tanpa memanggil AWS")
    p.add_argument("--execute", action="store_true", help="Kirim Training Job ke AWS SageMaker")
    p.add_argument("--instance-type", default="ml.m5.large")
    args = p.parse_args(argv)

    bucket = os.getenv("S3_BUCKET", "dataco-mlops-kelompok-d")
    region = os.getenv("AWS_REGION", "us-east-1")
    env_role = os.getenv("SAGEMAKER_ROLE_ARN")
    account = _resolve_account_id(env_role)
    role_arn = env_role or f"arn:aws:iam::{account}:role/LabRole"
    image_uri = os.getenv(
        "TRAINING_IMAGE_URI",
        f"{account}.dkr.ecr.{region}.amazonaws.com/dataco-shipping-eta:latest",
    )

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    cfg = build_training_job_config(
        job_name=f"dataco-eta-{stamp}",
        role_arn=role_arn,
        training_image=image_uri,
        train_s3_uri=f"s3://{bucket}/processed/",
        output_s3_uri=f"s3://{bucket}/models/",
        instance_type=args.instance_type,
        min_mae_improvement=float(os.getenv("MIN_MAE_IMPROVEMENT", "0.02")),
    )

    if args.execute and not args.dry_run:
        sm = boto3.client("sagemaker", region_name=region)
        resp = sm.create_training_job(**cfg)
        print("SageMaker Training Job dikirim:", resp["TrainingJobArn"])
    else:
        print("=== DRY RUN (Biaya $0) - Payload CreateTrainingJob ===")
        print(json.dumps(cfg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
