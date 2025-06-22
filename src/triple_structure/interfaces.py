from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict
from networkx import DiGraph


class AbstractTriple(BaseModel, ABC):
    '''
    Interface for spatial relationship triples.
    Defines basic functions to implement.
    '''
    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    @abstractmethod
    def get_basic_triple(self) -> 'AbstractTriple':
        '''
        Provides a basic triple representation. This is useful if one uses triple classes that add data like booleans or notes.

        Returns:
            AbstractTriple: A most basic triple implementation without any additional data.
        '''
        ...

    @abstractmethod
    def part_of_model(self) -> bool:
        '''
        Returns if this triple is seen as a part of its model. A triple can be part of a TripleContainer without beeing part of the
        model represented by this container. For example, this could be indicated by an additional boolean attribute.

        Returns:
            bool: True if the triple is part of the model, else: False
        '''
        ...


class TripleContainer[T: AbstractTriple](BaseModel, ABC):
    '''
    Interface for a model of spatial relationship knowledge as a container of triples.
    Defines basic functions to implement.
    '''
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
