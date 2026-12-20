pipeline {
    agent any

    environment {
        REGISTRY = 'localhost:5000'
        IMAGE_TAG = 'v1'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Validate Python') {
            steps {
                sh 'python3 -m compileall -q app mlflow'
            }
        }

        stage('Build Docker Images') {
            steps {
                sh '''
                docker build -f docker/Dockerfile.streamlit -t llm-streamlit:${IMAGE_TAG} .
                docker build -f docker/Dockerfile.mlflow -t llm-mlflow:${IMAGE_TAG} .
                '''
            }
        }

        stage('Smoke Tests') {
            steps {
                sh '''
                docker run --rm llm-streamlit:${IMAGE_TAG} python -c "import streamlit, chromadb, sentence_transformers"
                docker run --rm llm-mlflow:${IMAGE_TAG} python -c "import mlflow, llama_cpp"
                '''
            }
        }

        stage('Push to Registry') {
            steps {
                sh '''
                docker tag llm-streamlit:${IMAGE_TAG} ${REGISTRY}/llm-streamlit:${IMAGE_TAG}
                docker tag llm-mlflow:${IMAGE_TAG} ${REGISTRY}/llm-mlflow:${IMAGE_TAG}
                docker push ${REGISTRY}/llm-streamlit:${IMAGE_TAG}
                docker push ${REGISTRY}/llm-mlflow:${IMAGE_TAG}
                '''
            }
        }
        stage('Deploy to Kubernetes') {
            steps {
                sh '''
                export KUBECONFIG=/var/lib/jenkins/.kube/config

                docker save llm-streamlit:${IMAGE_TAG} | docker exec -i minikube ctr -n k8s.io images import -

                docker save llm-mlflow:${IMAGE_TAG} | docker exec -i minikube ctr -n k8s.io images import -

                kubectl apply -f k8s/deployment.yaml

                kubectl rollout restart deployment/streamlit deployment/mlflow deployment/model-serving -n llm-system

                kubectl get deployments -n llm-system
                kubectl get pods -n llm-system
                '''
            }
        }

    }

    post {
        success {
            echo 'CI/CD pipeline completed successfully!'
        }
        failure {
            echo 'Pipeline failed. Check console output.'
        }
    }
}
