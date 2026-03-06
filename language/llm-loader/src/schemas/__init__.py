from typing import TypedDict, Any

class ModelConfig(TypedDict):
    model_name: str
    model_version: str
    parameters: dict[str, Any]

class ConversionResult(TypedDict):
    success: bool
    message: str
    data: list[dict[str, Any]]
