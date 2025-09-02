from pydantic import BaseModel, Field, ConfigDict
from collections.abc import Mapping
from typing import TypedDict

class EvalReport(BaseModel):
    '''Data-Container for evaluation results.

    Args:
        eval_name (str):                            the name of the evaluation method used
        overall (float | None):                     the overall evaluation (i.e. comparison) value
        relationships (Mapping[str, float | None]): a dict-like structure with names of relationships as strings and
                                                    the corresponding evaluation values (i.e. comparison-values) as values
    '''
    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    eval_name: str = Field(frozen=True)
    overall: float | None = Field(frozen=True)
    relationships: Mapping[str, float | None] = Field(frozen=True)


class CountDict(TypedDict):
    '''Simple data container for internal usage in evaluation modul. Provides a strict typed return and parameter type
    for methods which work with counting (e.g. counting True Positives or counting constraint violations).
    This is more or less for ease of use to prevent writing complex types too often.
    '''
    overall: int
    relationships: Mapping[str, int]
