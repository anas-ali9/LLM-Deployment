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
    }

    post {
        success {
            echo 'CI pipeline completed successfully!'
        }
        failure {
            echo 'Pipeline failed. Check console output.'
        }
    }
}
