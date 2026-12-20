# LLM-Deployment

## Punjab Property Law AI Assistant

An end-to-end LLM deployment and MLOps project that answers
questions from Punjab property law documents using
Retrieval-Augmented Generation (RAG).

**Developer:** Anas Ali  
**University:** University of Lahore

## Technology Stack

| Component | Technology |
|---|---|
| Language Model | Qwen2.5-1.5B-Instruct |
| Quantization | GGUF Q4_K_M |
| Inference Engine | llama.cpp |
| User Interface | Streamlit |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Experiment Tracking | MLflow |
| Model Registry | MLflow Model Registry |
| Model Serving | MLflow PyFunc |
| Containerization | Docker and Docker Compose |
| CI/CD | Jenkins |
| Container Registry | Local Docker Registry |
| Orchestration | Kubernetes and Minikube |
| Monitoring | Prometheus and Grafana |

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit GUI]
    B --> C[Sentence Transformer]
    C --> D[ChromaDB]
    D --> E[Retrieved Document Context]
    E --> F[Inference Selector]
    F --> G[MLflow Model Serving]
    F --> H[Local llama.cpp]
    G --> I[Qwen 1.5B]
    H --> I
    I --> B
    H --> J[Prometheus]
    J --> K[Grafana]
```

## CI/CD Architecture

```mermaid
flowchart LR
    A[GitHub] --> B[Jenkins]
    B --> C[Python Validation]
    C --> D[Docker Build]
    D --> E[Smoke Tests]
    E --> F[Local Registry]
    F --> G[Minikube Deployment]
```

## Repository Structure

```text
LLM-Deployment/
├── app/
│   ├── main.py
│   ├── ingest.py
│   ├── rag.py
│   ├── rag_local.py
│   ├── rag_remote.py
│   └── metrics.py
├── data/
├── docker/
├── mlflow/
├── k8s/
├── monitoring/
│   ├── prometheus.yml
│   └── grafana-dashboard.json
├── Jenkinsfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/anas-ali9/LLM-Deployment.git
cd LLM-Deployment

python3 -m venv venv
source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r docker/requirements-app.txt

pip install --extra-index-url \
https://abetlen.github.io/llama-cpp-python/whl/cpu \
-r docker/requirements-mlflow.txt

pip install huggingface-hub
```

## Model Preparation

Download the quantized Qwen model from:

https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF

Store the following model file in the models directory:

```text
models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Prepare the embedding model:

```bash
mkdir -p models

python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('models/embedding')"
```

Ingest the property law document:

```bash
python app/ingest.py
```

The supplied document was processed into 40 searchable chunks
across 10 PDF pages.

## Local Inference Mode

The application supports a resource-efficient local mode
that does not require a separate MLflow serving process.

```bash
RAG_MODE=local python -m streamlit run app/main.py \
--server.address=0.0.0.0 --server.port=8501
```

Open http://localhost:8501.

## MLflow Tracking and Model Registration

Start the tracking server:

```bash
mlflow server \
--backend-store-uri sqlite:///mlflow/tracking.db \
--default-artifact-root ./mlflow/artifacts \
--host 0.0.0.0 \
--port 5001 \
--workers 1
```

In a separate terminal with the virtual environment activated:

```bash
python mlflow/register.py
```

Registered model: Qwen-Property-Law.

The original development environment successfully registered
and served the Qwen model through MLflow PyFunc.

## Docker Deployment

Build the application images:

```bash
docker build -f docker/Dockerfile.streamlit \
-t llm-streamlit:v1 .

docker build -f docker/Dockerfile.mlflow \
-t llm-mlflow:v1 .
```

Start the containerized services:

```bash
docker compose up -d
```

Docker Compose requires the prepared embedding model,
ChromaDB data, MLflow tracking database and registered
model artifacts.

The supplied configuration references development-specific
artifact paths and model versions. Adjust these to match
the local environment after registering the model.

## Kubernetes Deployment

The Kubernetes manifests define four deployments and services:

- Streamlit
- ChromaDB
- MLflow Tracking
- MLflow Model Serving

Prepare Minikube, load the required Docker images and make
the model artifacts and databases available under:

```text
/mnt/llm-project/
```

The supplied manifest uses hostPath volumes and references
the registered model artifact from the development environment.
These paths must be adjusted when reproducing the project
with a newly registered model.

```bash
kubectl create namespace llm-system \
--dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f k8s/deployment.yaml

kubectl get pods -n llm-system

kubectl port-forward --address 0.0.0.0 \
-n llm-system svc/streamlit 8501:8501
```

The MLflow and model-serving deployments use the Recreate
strategy to avoid overlapping model instances and reduce
resource contention.

## Jenkins CI/CD

The declarative Jenkins pipeline implements:

1. GitHub checkout
2. Python syntax validation
3. Docker image builds
4. Dependency smoke tests
5. Push to a local Docker registry
6. Image import and Kubernetes deployment

Jenkins requires Docker permissions, kubectl, an existing
Minikube cluster and an authorized Kubernetes configuration.

The local registry uses localhost:5000.

## Monitoring

Prometheus collects local application metrics on port 9108.

Metrics include:

- Total submitted questions
- Successful responses
- Failed responses
- End-to-end inference latency
- Application health

Start Prometheus:

```bash
docker run -d --name llm-prometheus \
--add-host=host.docker.internal:host-gateway \
-p 9090:9090 \
-v "$PWD/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
-v llm-prometheus-data:/prometheus \
prom/prometheus:v3.5.0
```

Start Grafana:

```bash
docker run -d --name llm-grafana \
--add-host=host.docker.internal:host-gateway \
-p 3000:3000 \
-v llm-grafana-data:/var/lib/grafana \
grafana/grafana:12.1.0
```

Configure the Grafana Prometheus data source using:

http://host.docker.internal:9090

Import monitoring/grafana-dashboard.json.

## Service Ports

| Service | Port |
|---|---|
| Streamlit | 8501 |
| MLflow Tracking | 5001 |
| MLflow Model Serving | 5002 |
| ChromaDB | 8000 |
| Jenkins | 8085 |
| Docker Registry | 5000 |
| Prometheus | 9090 |
| Grafana | 3000 |
| Application Metrics | 9108 |

## Validation Results

- Local RAG chatbot: successfully demonstrated.
- MLflow model registration and serving: verified.
- Docker image builds: successful.
- Jenkins CI/CD pipeline: successful.
- Kubernetes: all four pods achieved 1/1 readiness.
- MLflow Kubernetes readiness endpoint: HTTP 200.
- Prometheus and Grafana local inference monitoring: verified.

## Known Limitations

The development environment uses an 8 GB RAM laptop with
WSL2 and CPU-based inference. Running the entire stack
simultaneously creates significant memory and disk I/O pressure.

Although all Kubernetes pods achieved readiness, end-to-end
browser access and chatbot inference through Kubernetes were
not successfully verified in the final deployment.

Monitoring currently instruments the local inference path,
rather than the separate MLflow model-serving process.

Model weights, generated databases, virtual environments,
credentials and large MLflow artifacts are intentionally
excluded from GitHub and must be prepared locally.

The application is an educational legal information assistant,
not a substitute for professional legal advice.
