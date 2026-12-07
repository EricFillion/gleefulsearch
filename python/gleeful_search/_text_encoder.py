"""Sentence Transformers adapter for Gleeful's text indexes."""

import json
from pathlib import Path

ENCODER_FILE = "text-encoder.json"
DEFAULT_MODEL_NAME = "Snowflake/snowflake-arctic-embed-xs"
DEFAULT_ENCODER = {
    "model_name": DEFAULT_MODEL_NAME,
    "revision": "d8c86521100d3556476a063fc2342036d45c106f",
}


def encoder_config(model_name):
    if model_name is None:
        return None
    if model_name is ... or model_name == DEFAULT_MODEL_NAME:
        return DEFAULT_ENCODER.copy()
    if not isinstance(model_name, (str, Path)) or not str(model_name).strip():
        raise ValueError("model_name must be a Hugging Face model ID or local directory")
    path = Path(model_name).expanduser()
    return {"model_name": str(path.resolve()) if path.is_dir() else str(model_name)}


def read_encoder_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(config, dict)
            or config.keys() - {"model_name", "revision"}
            or not isinstance(config.get("model_name"), str)
            or not config["model_name"].strip()
            or ("revision" in config and not isinstance(config["revision"], str))):
        raise ValueError("unsupported text encoder configuration")
    return config


def load_encoder(config):
    if config is None:
        raise ValueError("model_name=None disables text encoding; supply vectors or choose a text model")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        config["model_name"],
        revision=config.get("revision"),
        model_kwargs={"use_safetensors": True},
    )
