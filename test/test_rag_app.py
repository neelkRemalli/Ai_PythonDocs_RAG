"""Offline checks for the documentation RAG application."""

import tempfile
import unittest
import os
from pathlib import Path
from shutil import copy2
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda


class DeterministicEmbeddings(Embeddings):
    """Tiny local embedding model for predictable retrieval assertions."""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        lowered = text.casefold()
        return [float("python" in lowered), float("list" in lowered)]


class IngestionTests(unittest.TestCase):
    def test_documents_are_loaded_and_split(self):
        import ingestion

        source_pdf = Path(__file__).parents[1] / "docs-pdf" / "howto-enum.pdf"
        with tempfile.TemporaryDirectory() as temporary_directory:
            copy2(source_pdf, temporary_directory)
            with (
                patch.object(ingestion, "DOCUMENTS_DIR", Path(temporary_directory)),
                patch.object(ingestion, "DOCUMENTS_FILES", ("howto-enum.pdf",)),
            ):
                chunks = list(ingestion.ingest_documents())

        self.assertTrue(chunks)
        self.assertTrue(all(chunk.page_content.strip() for chunk in chunks))
        self.assertTrue(all("source" in chunk.metadata for chunk in chunks))

    def test_missing_documents_directory_fails_clearly(self):
        import ingestion

        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_directory = Path(temporary_directory) / "missing"
            with patch.object(ingestion, "DOCUMENTS_DIR", missing_directory):
                with self.assertRaisesRegex(
                    FileNotFoundError, "directory does not exist"
                ):
                    list(ingestion.load_documents())

    def test_only_configured_documents_are_loaded(self):
        import ingestion

        source_directory = Path(__file__).parents[1] / "docs-pdf"
        with tempfile.TemporaryDirectory() as temporary_directory:
            copy2(source_directory / "howto-enum.pdf", temporary_directory)
            copy2(source_directory / "howto-sockets.pdf", temporary_directory)
            with (
                patch.object(ingestion, "DOCUMENTS_DIR", Path(temporary_directory)),
                patch.object(ingestion, "DOCUMENTS_FILES", ("howto-enum.pdf",)),
            ):
                documents = list(ingestion.load_documents())

        self.assertTrue(documents)
        self.assertEqual(
            {document.metadata["source"] for document in documents},
            {"howto-enum.pdf"},
        )

    def test_missing_configured_document_fails_clearly(self):
        import ingestion

        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(ingestion, "DOCUMENTS_DIR", Path(temporary_directory)),
                patch.object(ingestion, "DOCUMENTS_FILES", ("missing.pdf",)),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "missing.pdf"):
                    list(ingestion.load_documents())


class ConfigurationTests(unittest.TestCase):
    def test_non_integer_settings_have_clear_errors(self):
        import config

        with patch.dict(os.environ, {"TEST_SETTING": "invalid"}):
            with self.assertRaisesRegex(ValueError, "TEST_SETTING must be an integer"):
                config._integer_setting("TEST_SETTING", 10)

    def test_missing_nvidia_key_has_actionable_error(self):
        import config

        with patch.object(config, "NVIDIA_API_KEY", None):
            with self.assertRaisesRegex(ValueError, "NVIDIA_API_KEY is missing"):
                config.require_nvidia_api_key()


class VectorStoreTests(unittest.TestCase):
    def test_vector_store_persists_safely_and_retrieves_relevant_document(self):
        import vector_store

        documents = [
            Document(
                page_content="Python is a programming language.",
                metadata={"source": "python"},
            ),
            Document(
                page_content="Lists are ordered collections in another language.",
                metadata={"source": "lists"},
            ),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_directory = Path(temporary_directory) / "index"
            with (
                patch.object(vector_store, "FAISS_INDEX_DIR", index_directory),
                patch.object(
                    vector_store,
                    "_create_embeddings",
                    return_value=DeterministicEmbeddings(),
                ),
            ):
                vector_store.create_vector_store(documents)
                loaded_store = vector_store.load_vector_store()
                matches = loaded_store.similarity_search("What is Python?", k=1)

                self.assertTrue((index_directory / "current.json").is_file())
                self.assertFalse(list(index_directory.rglob("*.pkl")))

        self.assertTrue(matches)
        self.assertEqual(matches[0].metadata["source"], "python")

    def test_embeddings_are_requested_in_bounded_batches(self):
        import vector_store

        class RecordingEmbeddings(DeterministicEmbeddings):
            def __init__(self):
                self.batch_sizes = []

            def embed_documents(self, texts):
                self.batch_sizes.append(len(texts))
                return super().embed_documents(texts)

        documents = [
            Document(
                page_content=("list document 3" if index == 3 else f"Python document {index}"),
                metadata={"id": index},
            )
            for index in range(5)
        ]
        embeddings = RecordingEmbeddings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(vector_store, "FAISS_INDEX_DIR", Path(temporary_directory)),
                patch.object(vector_store, "EMBEDDING_BATCH_SIZE", 2),
                patch.object(vector_store, "_create_embeddings", return_value=embeddings),
            ):
                chunk_count = vector_store.create_vector_store(iter(documents))
                loaded_store = vector_store.load_vector_store()
                matches = loaded_store.similarity_search("list", k=1)

        self.assertEqual(chunk_count, 5)
        self.assertEqual(embeddings.batch_sizes, [2, 2, 1])
        self.assertTrue(all(size <= 2 for size in embeddings.batch_sizes))
        self.assertEqual(matches[0].metadata["id"], 3)

    def test_failed_incremental_build_keeps_previous_generation_active(self):
        import vector_store

        class FailingEmbeddings(DeterministicEmbeddings):
            def __init__(self):
                self.calls = 0

            def embed_documents(self, texts):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("simulated embedding failure")
                return super().embed_documents(texts)

        old_document = Document(
            page_content="Python stable previous index",
            metadata={"source": "previous.pdf"},
        )
        new_documents = [
            Document(
                page_content=f"Python replacement document {index}",
                metadata={"source": "replacement.pdf"},
            )
            for index in range(3)
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_directory = Path(temporary_directory)
            with (
                patch.object(vector_store, "FAISS_INDEX_DIR", index_directory),
                patch.object(
                    vector_store,
                    "_create_embeddings",
                    return_value=DeterministicEmbeddings(),
                ),
            ):
                vector_store.create_vector_store([old_document])
                pointer_before = (index_directory / "current.json").read_bytes()

            with (
                patch.object(vector_store, "FAISS_INDEX_DIR", index_directory),
                patch.object(vector_store, "EMBEDDING_BATCH_SIZE", 1),
                patch.object(
                    vector_store,
                    "_create_embeddings",
                    return_value=FailingEmbeddings(),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated embedding failure"):
                    vector_store.create_vector_store(iter(new_documents))

                self.assertEqual(
                    (index_directory / "current.json").read_bytes(), pointer_before
                )
                loaded_store = vector_store.load_vector_store()
                matches = loaded_store.similarity_search("stable previous", k=1)
                generation_dirs = list(
                    (index_directory / "generations").iterdir()
                )

        self.assertEqual(len(generation_dirs), 1)
        self.assertEqual(matches[0].metadata["source"], "previous.pdf")

    def test_missing_vector_store_fails_clearly(self):
        import vector_store

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(
                vector_store, "FAISS_INDEX_DIR", Path(temporary_directory)
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError, "Vector store is missing"
                ):
                    vector_store.load_vector_store()

    def test_embedding_model_mismatch_requires_rebuild(self):
        import vector_store

        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(
                    vector_store, "FAISS_INDEX_DIR", Path(temporary_directory)
                ),
                patch.object(
                    vector_store,
                    "_create_embeddings",
                    return_value=DeterministicEmbeddings(),
                ),
            ):
                vector_store.create_vector_store(
                    [Document(page_content="Python is a language.")]
                )
                with patch.object(vector_store, "EMBEDDING_MODEL", "different-model"):
                    with self.assertRaisesRegex(
                        ValueError, "different embedding model"
                    ):
                        vector_store.load_vector_store()

    def test_corrupt_document_metadata_is_rejected(self):
        import json
        import vector_store

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_directory = Path(temporary_directory)
            with (
                patch.object(vector_store, "FAISS_INDEX_DIR", index_directory),
                patch.object(
                    vector_store,
                    "_create_embeddings",
                    return_value=DeterministicEmbeddings(),
                ),
            ):
                vector_store.create_vector_store(
                    [Document(page_content="Python is a language.")]
                )
                pointer = json.loads(
                    (index_directory / "current.json").read_text(encoding="utf-8")
                )
                manifest_path = (
                    index_directory
                    / "generations"
                    / pointer["generation"]
                    / "documents.json"
                )
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                document_id = next(iter(manifest["index_to_document_id"].values()))
                manifest["documents"] = {document_id: None}
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

                with self.assertRaisesRegex(
                    ValueError, "index or document data is invalid"
                ):
                    vector_store.load_vector_store()

    def test_empty_documents_are_rejected(self):
        import vector_store

        with self.assertRaises(ValueError):
            vector_store.create_vector_store([])


class RagChainTests(unittest.TestCase):
    def test_chain_uses_context_history_and_returns_text(self):
        import rag_chain

        seen_prompts = []
        retrieved = [
            Document(
                page_content="Python is a programming language.",
                metadata={"source": "guide.pdf"},
            )
        ]

        def answer_from_prompt(prompt_value):
            seen_prompts.append(prompt_value.to_string())
            return AIMessage(content="Python is a programming language.")

        with (
            patch.object(
                rag_chain,
                "create_retriever",
                return_value=RunnableLambda(lambda _question: retrieved),
            ),
            patch.object(rag_chain, "require_nvidia_api_key", return_value="test-key"),
            patch.object(
                rag_chain,
                "ChatNVIDIA",
                return_value=RunnableLambda(answer_from_prompt),
            ),
        ):
            answer = rag_chain.create_rag_chain().invoke(
                {
                    "question": "  What is Python?  ",
                    "chat_history": [HumanMessage(content="Earlier question")],
                }
            )

        self.assertEqual(answer, "Python is a programming language.")
        self.assertIn("Python is a programming language.", seen_prompts[0])
        self.assertIn("What is Python?", seen_prompts[0])
        self.assertIn("guide.pdf", seen_prompts[0])
        self.assertIn("Earlier question", seen_prompts[0])

    def test_invalid_question_is_rejected_before_retrieval(self):
        import rag_chain

        retriever = Mock()
        with (
            patch.object(
                rag_chain,
                "create_retriever",
                return_value=RunnableLambda(retriever),
            ),
            patch.object(rag_chain, "require_nvidia_api_key", return_value="test-key"),
            patch.object(
                rag_chain,
                "ChatNVIDIA",
                return_value=RunnableLambda(lambda _: ""),
            ),
        ):
            chain = rag_chain.create_rag_chain()
            with self.assertRaisesRegex(ValueError, "Enter a question"):
                chain.invoke({"question": "   "})
        retriever.invoke.assert_not_called()

    def test_question_over_configured_limit_is_rejected(self):
        import rag_chain

        with (
            patch.object(rag_chain, "MAX_QUESTION_LENGTH", 5),
            patch.object(
                rag_chain,
                "create_retriever",
                return_value=RunnableLambda(lambda _: []),
            ),
            patch.object(
                rag_chain, "require_nvidia_api_key", return_value="test-key"
            ),
            patch.object(
                rag_chain,
                "ChatNVIDIA",
                return_value=RunnableLambda(lambda _: ""),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "5 characters or fewer"):
                rag_chain.create_rag_chain().invoke({"question": "123456"})


class StreamlitAppTests(unittest.TestCase):
    def setUp(self):
        import streamlit as st

        st.cache_resource.clear()

    def tearDown(self):
        import streamlit as st

        st.cache_resource.clear()

    def test_build_and_chat_flow(self):
        from streamlit.testing.v1 import AppTest

        answer = "Python is a programming language."
        fake_chain = Mock()
        fake_chain.invoke.return_value = answer

        with (
            patch("ingestion.ingest_documents", return_value=[Document("Python")]),
            patch("vector_store.create_vector_store", return_value=1) as create_store,
            patch("rag_chain.create_rag_chain", return_value=fake_chain),
        ):
            app = AppTest.from_file(str(Path(__file__).parents[1] / "main.py"))
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input)

            app.button[0].click().run()
            create_store.assert_called_once()
            self.assertIn("Vector store created with 1 chunks", app.success[0].value)

            app.chat_input[0].set_value("What is Python?").run()
            self.assertEqual(app.session_state["messages"][-1]["content"], answer)
            self.assertEqual(
                fake_chain.invoke.call_args.args[0]["question"], "What is Python?"
            )
            self.assertFalse(app.exception)

    def test_chat_without_index_shows_actionable_warning(self):
        from streamlit.testing.v1 import AppTest

        with patch("rag_chain.create_rag_chain", side_effect=FileNotFoundError):
            app = AppTest.from_file(str(Path(__file__).parents[1] / "main.py"))
            app.run()
            app.chat_input[0].set_value("What is Python?").run()

        self.assertIn("Build the vector store", app.warning[0].value)
        self.assertFalse(app.exception)

    def test_build_failure_does_not_expose_exception_details(self):
        from streamlit.testing.v1 import AppTest

        with patch(
            "ingestion.ingest_documents",
            side_effect=RuntimeError("sensitive provider detail"),
        ):
            app = AppTest.from_file(str(Path(__file__).parents[1] / "main.py"))
            app.run()
            app.button[0].click().run()

        self.assertIn("Could not build the knowledge base", app.error[0].value)
        self.assertNotIn("sensitive provider detail", app.error[0].value)
        self.assertFalse(app.exception)

    def test_production_mode_requires_password(self):
        from streamlit.testing.v1 import AppTest

        with (
            patch("config.APP_ENV", "production"),
            patch("config.APP_PASSWORD", None),
        ):
            app = AppTest.from_file(str(Path(__file__).parents[1] / "main.py"))
            app.run()

        self.assertIn("Set APP_PASSWORD", app.error[0].value)
        self.assertFalse(app.chat_input)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
