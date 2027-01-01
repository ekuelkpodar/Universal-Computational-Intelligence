"""Input-validation messages are short and readable: field path and problem, without the input echoed back."""
import pytest
from pydantic import BaseModel, ValidationError, field_validator
from ucip.core.engine import format_validation_error
from ucip.core.errors import InputValidationError
from ucip.core.registry import get_registry


class Point(BaseModel):
    x: float
    y: float


class Inputs(BaseModel):
    name: str
    points: list[Point]
    scale: float = 1.0

    @field_validator("scale")
    @classmethod
    def positive(cls, v):
        if v <= 0:
            raise ValueError("scale must be positive")
        return v


def _err(payload) -> ValidationError:
    with pytest.raises(ValidationError) as ei:
        Inputs.model_validate(payload)
    return ei.value


def test_paths_messages_and_count():
    msg = format_validation_error(_err({"points": [{"x": 1, "y": 2}, {"x": "a"}], "scale": -1}))
    assert msg.startswith("4 problems: ")
    assert "name: Field required" in msg
    assert "points[1].x: Input should be a valid number" in msg
    assert "points[1].y: Field required" in msg
    assert "scale: scale must be positive" in msg  # the validator's own words, without pydantic's "Value error, "


def test_single_problem_has_no_count():
    assert format_validation_error(_err({"name": "n", "points": [], "scale": 0})) == "scale: scale must be positive"


def test_input_is_not_echoed_and_no_urls():
    big = [{"x": i, "y": "secret-looking-value"} for i in range(200)]
    msg = format_validation_error(_err({"name": "n", "points": big}))
    assert "secret-looking-value" not in msg and "input_value" not in msg and "pydantic.dev" not in msg
    assert msg.startswith("200 problems: ") and msg.endswith("; and 180 more")  # capped at 20 listed


def test_engine_messages_use_it():
    with pytest.raises(InputValidationError) as ei:
        get_registry().get("numerical").validate_input("quad", {"expression": "exp(-x^2)"})
    assert str(ei.value) == "invalid input for numerical.quad: 2 problems: lower: Field required; upper: Field required"
