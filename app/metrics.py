from prometheus_client import (
    Counter, Histogram, Gauge, start_http_server
)
from functools import wraps
import time

QUESTIONS = Counter(
    "llm_questions_total",
    "Total questions submitted"
)

SUCCESS = Counter(
    "llm_success_total",
    "Successful LLM responses"
)

ERRORS = Counter(
    "llm_errors_total",
    "Failed LLM responses"
)

LATENCY = Histogram(
    "llm_inference_seconds",
    "End-to-end response latency",
    buckets=(1, 5, 10, 20, 30, 60, 120, 300, 600)
)

HEALTH = Gauge(
    "llm_application_health",
    "Application initialized"
)

start_http_server(9108, addr="0.0.0.0")
HEALTH.set(0)

def monitor_inference(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        QUESTIONS.inc()
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            SUCCESS.inc()
            return result
        except Exception:
            ERRORS.inc()
            raise
        finally:
            LATENCY.observe(time.perf_counter() - start)
    return wrapper
