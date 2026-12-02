"""Smoke test untuk kerangka MLOps: Step Functions ASL, IAM Policy, dan SageMaker payload."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.launch_sagemaker_job import (
    _resolve_account_id,
    build_training_job_config,
)
from infra.launch_sagemaker_job import (
    main as launch_main,
)


def test_step_functions_asl_structure() -> None:
    asl_path = ROOT / "infra" / "step_functions_pipeline.asl.json"
    asl = json.loads(asl_path.read_text(encoding="utf-8"))
    assert asl["StartAt"] == "ValidateAndETL"
    states = asl["States"]
    for required_state in [
        "ValidateAndETL",
        "NotifyQuarantineSNS",
        "FeatureEngineering",
        "TrainChallengerSageMaker",
        "EvaluatePromotionGate",
        "RegisterChampionModel",
        "FallbackKeepChampionSNS",
    ]:
        assert required_state in states

    # Pastikan Training punya Retry & Catch agar aman saat gagal
    train_state = states["TrainChallengerSageMaker"]
    assert len(train_state["Retry"]) >= 1
    assert len(train_state["Catch"]) >= 1
    assert train_state["Parameters"]["EnableManagedSpotTraining"] is True


def test_iam_policy_valid_json_and_prefixes() -> None:
    iam_path = ROOT / "infra" / "iam_least_privilege_policy.json"
    policy = json.loads(iam_path.read_text(encoding="utf-8"))
    assert policy["Version"] == "2012-10-17"
    s3_list = policy["Statement"][0]
    prefixes = s3_list["Condition"]["StringLike"]["s3:prefix"]
    assert {"raw/*", "processed/*", "models/*", "quarantine/*"}.issubset(set(prefixes))


def test_sagemaker_training_payload_cost_safe() -> None:
    cfg = build_training_job_config(
        job_name="test-job",
        role_arn="arn:aws:iam::123456789012:role/LabRole",
        training_image="123456789012.dkr.ecr.us-east-1.amazonaws.com/dataco:latest",
        train_s3_uri="s3://dummy/processed/",
        output_s3_uri="s3://dummy/models/",
    )
    assert cfg["EnableManagedSpotTraining"] is True
    assert cfg["StoppingCondition"]["MaxRuntimeInSeconds"] <= 600
    assert cfg["ResourceConfig"]["InstanceType"] == "ml.m5.large"


def test_resolve_account_id_from_labrole_arn(monkeypatch) -> None:
    monkeypatch.delenv("AWS_ACCOUNT_ID", raising=False)
    assert _resolve_account_id("arn:aws:iam::987654321098:role/LabRole") == "987654321098"


def test_sagemaker_cli_dry_run_exits_zero(capsys) -> None:
    rc = launch_main(["--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "EnableManagedSpotTraining" in out


def test_repo_mlops_files_exist() -> None:
    for rel in [
        "Dockerfile",
        "Makefile",
        ".env.example",
        ".github/workflows/ci.yml",
        "infra/setup_aws_s3.sh",
    ]:
        assert (ROOT / rel).exists(), f"Missing {rel}"
