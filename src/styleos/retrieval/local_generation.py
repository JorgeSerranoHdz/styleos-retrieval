"""Explicit, bounded inference settings for local reader experiments."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GenerationProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    profile_id: str = Field(min_length=1, max_length=80)
    context_tokens: int = Field(ge=4096, le=8192)
    max_tokens: int = Field(ge=256, le=4096)
    reasoning_budget: int = Field(ge=0, le=2048)
    temperature: float = Field(ge=0, le=1.5)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(ge=1, le=100)
    presence_penalty: float = Field(ge=0, le=2)
    seed: int = Field(ge=0, le=2**31 - 1)
    request_timeout_seconds: float = Field(ge=30, le=240)
    minimum_available_gib: float = Field(ge=8, le=20)

    @model_validator(mode="after")
    def preserve_answer_budget(self):
        if self.max_tokens - self.reasoning_budget < 768:
            raise ValueError("profile leaves insufficient final-answer budget")
        if self.context_tokens - self.max_tokens < 3072:
            raise ValueError("profile leaves insufficient source-context budget")
        return self


def load_generation_profile(path: Path | None):
    return GenerationProfile.model_validate_json(path.read_text()) if path else None


def configure_generation_command(command, profile):
    """Change explicit server flags, keeping the inherited default untouched."""
    command = list(command)
    for flag, value in (
        ("--reasoning-budget", str(profile.reasoning_budget)),
        ("--reasoning-format", "deepseek"),
        (
            "--chat-template-kwargs",
            '{"enable_thinking":true}'
            if profile.reasoning_budget
            else '{"enable_thinking":false}',
        ),
        ("--temp", str(profile.temperature)),
    ):
        command[command.index(flag) + 1] = value
    command.extend(["--reasoning", "on" if profile.reasoning_budget else "off"])
    return command
