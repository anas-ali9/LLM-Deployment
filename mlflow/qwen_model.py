import mlflow
from llama_cpp import Llama


class QwenModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        self.llm = Llama(
            model_path=context.artifacts["weights"],
            n_ctx=2048,
            n_threads=2,
            n_batch=128,
            n_gpu_layers=0,
            verbose=False
        )

    def predict(self, context, model_input, params=None):
        answers = []

        for prompt in model_input["prompt"]:
            response = self.llm.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a property law assistant. "
                            "Answer only from the supplied context. "
                            "Prefer amended legal provisions."
                        )
                    },
                    {"role": "user", "content": str(prompt)}
                ],
                max_tokens=100,
                temperature=0.1
            )

            answers.append(
                response["choices"][0]["message"]["content"]
            )

        return answers
