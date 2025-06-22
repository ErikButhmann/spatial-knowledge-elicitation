from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict
from networkx import DiGraph


class AbstractTriple(BaseModel, ABC):

    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    @abstractmethod
    def get_triple(self) -> 'AbstractTriple':
        ...

    @abstractmethod
    def part_of_model(self) -> bool:
        ...


class TripleContainer[T: AbstractTriple](BaseModel, ABC):

    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    @abstractmethod
    def get_model_entities(self) -> set[str]:
        ...

    @abstractmethod
    def get_all_entities(self) -> set[str]:
        ...

    @abstractmethod
    def get_model_relationships(self) -> set[str]:
        ...

    @abstractmethod
    def get_all_relationships(self) -> set[str]:
        ...

    @abstractmethod
    def get_model_triples(self) -> set[T]:
        ...

    @abstractmethod
    def get_all_triples(self) -> set[T]:
        ...

    @abstractmethod
    def get_graph(self) -> dict[str, DiGraph]:
        ...
