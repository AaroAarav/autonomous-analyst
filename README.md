# 🛡️ Autonomous Analyst Command Center

An enterprise-grade, containerized Edge AI pipeline that performs real-time multi-modal object detection, semantic memory retrieval, and autonomous risk evaluation using local Vision LLMs.

## 🧠 System Architecture

This system operates on a split-edge architecture:
1. **Bare-Metal Ingestion:** Captures frames via OpenCV, runs YOLO inference, and dispatches anomalies to the API gateway.
2. **Dockerized Intelligence:** A 4-tier microservice cluster orchestrating vector memory, relational telemetry, and a LangGraph cognitive agent.

**Flow:** `Webcam -> OpenCV Ingestion -> FastAPI -> LangGraph Agent -> Qdrant / Postgres -> Streamlit UI`

## ⚙️ Tech Stack
* **Orchestration:** Docker, Docker Compose
* **Agentic Framework:** LangGraph, LangChain
* **AI / ML:** Ollama (Moondream/Llama), YOLO, OpenAI CLIP (Embeddings)
* **Databases:** PostgreSQL (Relational Telemetry), Qdrant (Vector Memory)
* **Backend:** FastAPI, Python 3.12
* **Frontend:** Streamlit, Plotly

## 🚀 Quickstart

**1. Prerequisites**
* Docker Engine & Docker Compose installed.
* [Ollama](https://ollama.com/) installed on the host machine.
* Pull the Vision LLM: `ollama run moondream`

**2. Spin up the Microservice Cluster**
```bash
git clone [https://github.com/AaroAarav/autonomous_analyst.git](https://github.com/AaroAarav/autonomous_analyst.git)
cd autonomous_analyst
docker compose up --build -d