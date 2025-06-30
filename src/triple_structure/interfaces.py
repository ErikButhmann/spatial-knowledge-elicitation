from abc import ABC, abstractmethod
from collections.abc import Callable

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

    @abstractmethod
    def get_subject(self) -> str:
        '''
        Return the subject of the triple as a string.

        Returns:
            str: the subject
        '''
        ...

    @abstractmethod
    def get_predicate(self) -> str:
        '''
        Return the predicate of the triple as a string.

        Returns:
            str: the predicate
        '''
        ...

    @abstractmethod
    def get_object(self) -> str:
        '''
        Return the object of the triple as a string.

        Returns:
            str: the object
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
        '''
        Get the names of the (spatial) entities from triples that are marked as belonging to the model.

        Returns:
            set[str]: names of the (spatial) entities.
        '''
        ...

    @abstractmethod
    def get_all_entities(self) -> set[str]:
        '''
        Get the names of the (spatial) entities from all triples.

        Returns:
            set[str]: names of the (spatial) entities.
        '''
        ...

    @abstractmethod
    def get_model_predicates(self) -> set[str]:
        '''
        Get the names of the predicates from triples that are marked as belonging to the model.

        Returns:
            set[str]: names of the predicates.
        '''
        ...

    @abstractmethod
    def get_all_predicates(self) -> set[str]:
        '''
        Get the names of the predicates from all triples.

        Returns:
            set[str]: names of the predicates.
        '''
        ...

    @abstractmethod
    def get_model_triples(self) -> set[T]:
        '''
        Get the triples which belong to the model.

        Returns:
            set[T: AbstractTriple]: the triples.
        '''
        ...

    @abstractmethod
    def get_all_triples(self) -> set[T]:
        '''
        Get all triples of the TripleContainer.

        Returns:
            set[T: AbstractTriple]: the triples.
        '''
        ...

    @abstractmethod
    def get_model_triples_by_predicate(self) -> dict[str, set[T]]:
        '''
        Get the triples which belong to the model mapped to their predicate.

        Returns:
            dict[str, T: AbstractTriple]: a dict with the predicates as keys and sets of the triples with this predicate as values
        '''
        ...

    @abstractmethod
    def get_all_triples_by_predicate(self) -> dict[str, set[T]]:
        '''
        Get all triples of the TripleContainer mapped to their predicate.

        Returns:
            dict[str, T: AbstractTriple]: a dict with the predicates as keys and sets of the triples with this predicate as values
        '''
        ...

    @abstractmethod
    def get_graph(self) -> dict[str, DiGraph]:
        '''
        Provides a graph representation of the model represented by this Container. Returns a dictionary which keys are the predicates in the model.
        For each predicate there exists one networkx.DiGraph representing the graph for this specific predicate.

        Returns:
            dict[str, DiGraph]: dictionary with predicate names as keys and graphs as values
        '''
        ...


class TripleContainerGenerator[E, T:AbstractTriple](ABC):
    '''
    Interface for the generation of spatial relationship triple containers.
    Provides a contract (it's method) for methods that can create triples based on
    entities and relationships .
    '''

    @abstractmethod
    def create_triple_container(self, entities: E, relationships: list[Callable]) -> TripleContainer[T]:
        '''
        Contract for the creation of TripleContainers based on given entities and relationships

        Args:
            entities(E: any):   Any object that provides entities. Implementations of this method should
                                provide a binding for E, for example a geopandas.GeoDataFrame.
            relationships(list[Callable]):  A list of functions. Each function represents one relationship and
                                            should indicate (e.g. with boolean output) if the relationship is
                                            valid for two entities.
        
        Returns:
            TripleContainer[T: AbstractTriple]: A TripleContainer with the resulting triples.
        '''
        ...
