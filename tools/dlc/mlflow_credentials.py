from __future__ import annotations

from pathlib import Path

credential_names = ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")


def parse_mlflow_credentials(content: str) -> dict[str, str]:
    found = {}
    for line in content.splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() in credential_names and value.strip():
            found[key.strip()] = value.strip()
    missing = [name for name in credential_names if name not in found]
    if missing:
        raise ValueError(
            "MLflow credential file is missing required fields: " + ", ".join(missing)
        )
    return found


def load_mlflow_credentials(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"MLflow credential file not found: {path}")
    return parse_mlflow_credentials(path.read_text(encoding="utf-8"))


def pai_mlflow_environment_arguments(credentials: dict[str, str]) -> list[str]:
    if set(credentials) != set(credential_names):
        raise ValueError(
            "MLflow credentials must contain the expected username and password"
        )
    return [
        argument
        for name in credential_names
        for argument in ("--env", f"{name}={credentials[name]}")
    ]


def redact_mlflow_output(text: str, credentials: dict[str, str]) -> str:
    redacted = text
    values = sorted(
        (value for value in credentials.values() if value),
        key=len,
        reverse=True,
    )
    for value in values:
        redacted = redacted.replace(value, "[REDACTED]")
    return redacted
