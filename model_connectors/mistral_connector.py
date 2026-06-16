"""
Mistral via Ollama (local) or the Mistral AI cloud API.
Defaults to local Ollama with model='mistral'.
"""
from typing import Optional
from model_connectors.ollama_connector import OllamaConnector
from model_connectors.base import LLMResponse


class MistralConnector(OllamaConnector):
    provider = "mistral"

    def __init__(self, model: Optional[str] = None):
        super().__init__(model=model or "mistral")
        self.model_name = model or "mistral"
