"""Opt-in integration test using the configured NVIDIA models and API."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

import config
import rag_chain
import vector_store


@unittest.skipUnless(
    config.NVIDIA_API_KEY and config.NVIDIA_API_KEY.strip(),
    "NVIDIA_API_KEY is not configured; skipping live integration test.",
)
class NvidiaRagIntegrationTests(unittest.TestCase):
    def test_build_index_and_answer_from_test_document(self):
        document = Document(
            page_content=(
                "The Acme widget has the launch code COBALT-731. "
                "This code identifies the widget's initial production release."
            ),
            metadata={"source": "integration-test"},
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_directory = Path(temporary_directory) / "faiss_index"
            with patch.object(vector_store, "FAISS_INDEX_DIR", index_directory):
                vector_store.create_vector_store([document])

                active_generation = json.loads(
                    (index_directory / "current.json").read_text(encoding="utf-8")
                )["generation"]
                generation_directory = (
                    index_directory / "generations" / active_generation
                )
                self.assertTrue((generation_directory / "index.faiss").is_file())
                self.assertTrue((generation_directory / "documents.json").is_file())

                answer = rag_chain.create_rag_chain().invoke(
                    {"question": "What is the Acme widget's launch code?"}
                )

        self.assertRegex(answer.casefold(), r"cobalt[ -]?731")


if __name__ == "__main__":
    unittest.main()
