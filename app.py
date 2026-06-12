"""Flask API that exposes the Agentic RAG agent.

Endpoints
---------
GET  /health   -> simple liveness + config check
POST /ingest   -> (re)build the index from files in the data/ folder
POST /ask      -> run the agentic loop on a question

Run locally:
    python app.py
Then open the interactive Swagger UI at:
    http://localhost:5001/apidocs
"""

from __future__ import annotations

from flasgger import Swagger
from flask import Flask, jsonify, render_template, request
from openai import APIConnectionError, APIError

from agent.agentic_rag import run_agent
from agent.config import get_config
from agent.ingest import ingest, save_uploads

app = Flask(__name__)

def _llm_error_response(exc: Exception):
    """Build a friendly 503 when a call to the LLM/embedding server fails.

    Distinguishes a true connection failure (server unreachable) from an
    error the server actively returned (e.g. 413 payload too large, 429
    rate limit, 5xx) so the message isn't misleading.
    """
    cfg = get_config()
    if isinstance(exc, APIConnectionError):
        error = "Could not reach the LLM/embedding server."
        hint = (
            "Make sure your OpenAI-compatible server is running and that "
            "'base_url', 'model', and the embedding model in "
            "agent/config.yaml are correct."
        )
    else:
        status = getattr(exc, "status_code", None)
        error = f"The LLM/embedding server returned an error{f' (HTTP {status})' if status else ''}."
        hint = (
            "This is a server-side error, not a connectivity problem. Check "
            "the 'detail' field for the exact cause (e.g. payload too large, "
            "rate limit, or context length exceeded)."
        )
    return jsonify({
        "error": error,
        "detail": str(exc),
        "hint": hint,
        "llm_base_url": cfg.llm.base_url,
        "llm_model": cfg.llm.model,
        "embedding_model": cfg.embeddings.model,
    }), 503

# Swagger UI is served at /apidocs and the raw spec at /apispec_1.json
Swagger(app, template={
    "info": {
        "title": "Agentic RAG API",
        "description": "Agentic-Loop RAG with step-back prompting over a custom "
                       "OpenAI-compatible LLM. Ingest documents, then ask "
                       "questions answered with grounded citations.",
        "version": "1.0.0",
    },
})


@app.get("/")
def index():
    """Serve the single-page frontend.
    ---
    tags:
      - System
    responses:
      200:
        description: The interactive web UI.
    """
    cfg = get_config()
    return render_template(
        "index.html",
        llm_model=cfg.llm.model,
        embedding_model=cfg.embeddings.model,
        llm_base_url=cfg.llm.base_url,
    )


@app.get("/health")
def health():
    """Health check.
    Returns server status and the active LLM / embedding settings.
    ---
    tags:
      - System
    responses:
      200:
        description: Server is up; echoes active configuration.
        schema:
          type: object
          properties:
            status: {type: string, example: ok}
            llm_base_url: {type: string, example: "http://localhost:8000/v1"}
            llm_model: {type: string, example: my-custom-llm}
            embedding_model: {type: string, example: my-embedding-model}
    """
    cfg = get_config()
    return jsonify({
        "status": "ok",
        "llm_base_url": cfg.llm.base_url,
        "llm_model": cfg.llm.model,
        "embedding_model": cfg.embeddings.model,
    })


@app.post("/ingest")
def ingest_route():
    """Build the index.
    Upload one or more documents (.txt/.md/.pdf) with the Browse button below,
    or leave it empty to (re)index whatever is already in the data/ folder.
    Uploaded files are saved to data/, then chunked, embedded, and indexed.
    ---
    tags:
      - Knowledge Base
    consumes:
      - multipart/form-data
    parameters:
      - in: formData
        name: files
        type: file
        required: false
        description: Document to add to the knowledge base (.txt/.md/.pdf).
    responses:
      200:
        description: Index built successfully.
        schema:
          type: object
          properties:
            status: {type: string, example: ok}
            uploaded: {type: array, items: {type: string}}
            files: {type: array, items: {type: string}}
            chunks: {type: integer, example: 12}
      400:
        description: No supported documents were found in data/.
      503:
        description: The LLM/embedding server is unreachable.
    """
    uploaded = save_uploads(request.files.getlist("files"))
    try:
        result = ingest()
    except (APIConnectionError, APIError) as exc:
        return _llm_error_response(exc)

    result["uploaded"] = uploaded
    code = 200 if result["status"] == "ok" else 400
    return jsonify(result), code


@app.post("/ask")
def ask_route():
    """Ask a question.
    Runs the agentic loop (step-back transform -> retrieve -> grade ->
    accumulate -> reflect -> generate) and returns a grounded answer.
    ---
    tags:
      - Agent
    parameters:
      - in: body
        name: body
        required: true
        schema:
          type: object
          required: [query]
          properties:
            query:
              type: string
              example: What is the agentic loop in RAG?
    responses:
      200:
        description: A grounded answer with sources and the loop trace.
        schema:
          type: object
          properties:
            query: {type: string}
            answer: {type: string}
            iterations: {type: integer, example: 2}
            sources: {type: array, items: {type: string}}
            trace:
              type: array
              items:
                type: object
                properties:
                  iteration: {type: integer}
                  step_back_question: {type: string}
                  relevant_chunks_added: {type: integer}
                  context_pool_size: {type: integer}
      400:
        description: Missing 'query' field.
      409:
        description: Index not built yet (call /ingest first).
    """
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Field 'query' is required."}), 400

    try:
        result = run_agent(query)
    except (APIConnectionError, APIError) as exc:
        return _llm_error_response(exc)
    except RuntimeError as exc:
        # Most common case: index not built yet.
        return jsonify({"error": str(exc)}), 409

    return jsonify(result)


if __name__ == "__main__":
    # Port 5001 avoids clashing with macOS AirPlay on 5000.
    app.run(host="0.0.0.0", port=5001, debug=True)
