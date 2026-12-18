from pathlib import Path
from importlib.metadata import version

import mlflow
from mlflow.models import ModelSignature
from mlflow.types import Schema, ColSpec

from qwen_model import QwenModel

ROOT = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("Punjab-Property-Law-LLM")

signature = ModelSignature(
    inputs=Schema([ColSpec("string", "prompt")]),
    outputs=Schema([ColSpec("string")])
)

with mlflow.start_run(run_name="Qwen-1.5B-Q4"):

    mlflow.log_params({
        "model": "Qwen2.5-1.5B-Instruct",
        "quantization": "Q4_K_M",
        "context_window": 2048,
        "cpu_threads": 2,
        "max_tokens": 100,
        "temperature": 0.1,
        "embedding_model": "all-MiniLM-L6-v2",
        "vector_database": "ChromaDB"
    })

    model_info = mlflow.pyfunc.log_model(
        name="qwen_model",
        python_model=QwenModel(),
        code_paths=[str(ROOT / "mlflow/qwen_model.py")],
        artifacts={
            "weights": str(
                ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
            )
        },
        signature=signature,
        pip_requirements=[
            f"mlflow=={version('mlflow')}",
            f"llama-cpp-python=={version('llama-cpp-python')}",
            f"pandas=={version('pandas')}"
        ],
        registered_model_name="Qwen-Property-Law"
    )

    print("Model URI:", model_info.model_uri)
    print("MODEL REGISTRATION SUCCESSFUL")
