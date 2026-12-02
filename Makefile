PYTHON := python
BUCKET ?= dataco-mlops-kelompok-d
REGION ?= us-east-1

.PHONY: help install lint test etl features train-local sagemaker-dryrun s3-setup docker-build api

help:
	@echo "Perintah proyek DataCo MLOps:"
	@echo "  make install           - Install dependencies"
	@echo "  make lint              - Lint kode dengan ruff"
	@echo "  make test              - Jalankan semua pytest (data, features, MLOps)"
	@echo "  make etl               - Jalankan T2 ETL + Pandera"
	@echo "  make features          - Jalankan T3 Feature Engineering + leakage check"
	@echo "  make train-local       - Jalankan kerangka training lokal (hemat biaya \$0)"
	@echo "  make sagemaker-dryrun  - Cek payload SageMaker job tanpa eksekusi AWS"
	@echo "  make s3-setup          - Buat S3 bucket & prefix di AWS"
	@echo "  make docker-build      - Build Docker image FastAPI/training"
	@echo "  make api               - Jalankan FastAPI lokal di port 8000"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

lint:
	ruff check src tests scripts

test:
	pytest -v tests/

etl:
	$(PYTHON) -m src.data.etl --input data/raw/DataCoSupplyChainDataset.csv \
		--processed data/processed --quarantine data/quarantine

features:
	$(PYTHON) -m src.features.build_features --input data/processed/orders.parquet \
		--output data/processed/features.parquet --leakage-check

train-local:
	$(PYTHON) -m src.models.train_sagemaker \
		--train-dir data/processed --model-dir models --output-dir models

sagemaker-dryrun:
	$(PYTHON) infra/launch_sagemaker_job.py --dry-run

s3-setup:
	bash infra/setup_aws_s3.sh $(BUCKET) $(REGION)

docker-build:
	docker build -t dataco-shipping-eta:latest .

api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
