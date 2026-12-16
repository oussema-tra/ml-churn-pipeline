.PHONY: mlflow mlflow-stop mlflow-logs mlflow-train

mlflow:
	docker compose up -d mlflow

mlflow-stop:
	docker compose down

mlflow-logs:
	docker compose logs -f mlflow

mlflow-train:
	python pipeline_prefect.py --flow experiments
