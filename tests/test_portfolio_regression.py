"""Offline regression tests; no embedding download or LLM credentials."""
import faiss
import numpy as np
from unittest.mock import Mock, patch
from app.rag_pipeline import Document, RAGPipeline
from app.llm_providers import MockProvider, create_llm_provider

def test_faiss_missing_ids_and_score_isolation(tmp_path):
    pipeline = RAGPipeline(index_dir=str(tmp_path))
    original = Document("a", "sample")
    pipeline._documents = [original, Document("b", "other")]
    pipeline._embedder = Mock()
    pipeline._embedder.encode.return_value = [[1.0, 0.0]]
    pipeline._index = faiss.IndexFlatIP(2)
    pipeline._index.add(np.array([[1., 0.]], dtype="float32"))
    result = pipeline.retrieve("sample", 10)
    assert [doc.id for doc in result] == ["a"]
    assert original.metadata == {}
    assert result[0].metadata["score"] == 1.0

def test_zero_chunk_overlap(tmp_path):
    pipeline = RAGPipeline(index_dir=str(tmp_path), chunk_overlap=0)
    assert pipeline.chunk_overlap == 0

def test_mock_is_explicit():
    assert "Mock provider" in MockProvider().generate("q", ["source"])
    assert "No context" in MockProvider().generate("q", [])

def test_remote_provider_uses_configured_endpoint():
    with patch("app.llm_providers.httpx.post") as post:
        post.return_value.json.return_value = {"choices": [{"message": {"content": "answer"}}]}
        provider = create_llm_provider("openai", api_key="test-key", model="test-model")
        assert provider.generate("q", ["source"]) == "answer"
        assert post.call_args.args[0] == "https://api.openai.com/v1/chat/completions"
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"
