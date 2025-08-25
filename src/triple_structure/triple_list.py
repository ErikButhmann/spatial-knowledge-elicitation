from typing import Any, Self, override

from pydantic import Field
from networkx import DiGraph

from src.serialization.interfaces import serializable
from src.triple_structure.interfaces import TripleContainer, AbstractTriple

class TripleList[T: AbstractTriple](TripleContainer[T], serializable):
    '''Implementation of a spatial relationship model using a list of triples.'''

    # note: since we use a list here, equality tests of two TripleLists with exactly the same Triples in a different order will return False
    triples: list[T] = Field(frozen=True, title='Triples', description='A list of triples. Each triple has a subject, a predicate, and an object.')

    # private attributes for speeding up retrieval of sets
    # these attributes are not considered as Fields and therefore not part of the pydantic model
    # these attributes are considered as instance variables by pydantic. Note that this is a difference to standard python
    _model_entities: set[str] = set()
    _model_predicates: set[str] = set()
    _model_triples: set[T] = set()
    _model_triples_by_predicate: dict[str, set[T]] = dict()
    _graph: dict[str, DiGraph] = dict()

    @override
    def get_model_entities(self) -> set[str]:
        '''
        Get the names of the (spatial) entities from triples that are marked as belonging to the model.

        Returns:
            set[str]: names of the (spatial) entities.
        '''
        if not self._model_entities:
            entities_set = set()
            for triple in self.triples:
                if triple.part_of_model():
                    entities_set.add(triple.get_subject())
                    entities_set.add(triple.get_object())
            self._model_entities = entities_set
        return self._model_entities

    @override
    def get_all_entities(self) -> set[str]:
        '''
        Get the names of the (spatial) entities from all triples.

        Returns:
            set[str]: names of the (spatial) entities.
        '''
        entities_set = set()
        for triple in self.triples:
            entities_set.add(triple.get_subject())
            entities_set.add(triple.get_object())
        return entities_set

    @override
    def get_model_predicates(self) -> set[str]:
        '''
        Get the names of the predicates from triples that are marked as belonging to the model.

        Returns:
            set[str]: names of the predicates.
        '''
        if not self._model_predicates:
            self._model_predicates = {triple.get_predicate() for triple in self.triples if triple.part_of_model()}
        return self._model_predicates

    @override
    def get_all_predicates(self) -> set[str]:
        '''
        Get the names of the predicates from all triples.

        Returns:
            set[str]: names of the predicates.
        '''
        return {triple.get_predicate() for triple in self.triples}

    @override
    def get_model_triples(self) -> set[T]:
        '''
        Get the triples which belong to the model.

        Returns:
            set[T: AbstractTriple]: the triples.
        '''
        if not self._model_triples:
            self._model_triples = {triple for triple in self.triples if triple.part_of_model()} # type: ignore
            #(pylance does not recognize set comprehension correctly and frozen triples are hashable)
        return self._model_triples

    @override
    def get_all_triples(self) -> set[T]:
        '''
        Get all triples of the model.

        Returns:
            set[T: AbstractTriple]: the triples.
        '''
        return {triple for triple in self.triples} # type: ignore
        # (pylance does not recognize set comprehension correctly and frozen triples are hashable)

    @override
    def get_model_triples_by_predicate(self) -> dict[str, set[T]]:
        '''
        Get the triples which belong to the model mapped to their predicate.

        Returns:
            dict[str, T: AbstractTriple]: a dict with the predicates as keys and sets of the triples with this predicate as values
        '''
        if not self._model_triples_by_predicate:
            triples_by_predicate: dict[str, set[T]] = {pred: set() for pred in self.get_model_predicates()}
            for triple in self.triples:
                if triple.part_of_model():
                    triples_by_predicate[triple.get_predicate()].add(triple)
            self._model_triples_by_predicate = triples_by_predicate
        return self._model_triples_by_predicate

    @override
    def get_all_triples_by_predicate(self) -> dict[str, set[T]]:
        '''
        Get all triples of the TripleContainer mapped to their predicate.

        Returns:
            dict[str, T: AbstractTriple]: a dict with the predicates as keys and sets of the triples with this predicate as values
        '''
        triples_by_predicate: dict[str, set[T]] = {pred: set() for pred in self.get_all_predicates()}
        for triple in self.triples:
            triples_by_predicate[triple.get_predicate()].add(triple)
        self._model_triples_by_predicate = triples_by_predicate
        return triples_by_predicate

    @override
    def get_graph(self) -> dict[str, DiGraph]:
        '''
        Provides a graph representation of the model represented by this Container. Returns a dictionary which keys are the predicates in the model.
        For each predicate there exists one networkx.DiGraph representing the graph for this specific predicate.
        An edge is only drawn if the predicate is part of the model for these two entities as denotet by the part_of_model() method of the triple.

        Returns:
            dict[str, DiGraph]: dictionary with predicate names as keys and graphs as values
        '''
        if not self._graph:
            # entities and relationships are needed in the following
            # therefore, we need to create these sets if they are not present yet
            if not self._model_entities:
                # get_model_entities() overwrites self._model_entities, so this assignment is not neccessary but done anyway for safety reasons since the assignment in get_model_entities() is implicit
                self._model_entities = self.get_model_entities()
            if not self._model_predicates:
                # get_model_predicates() overwrites self._model_predicates, so this assignment is not neccessary but done anyway for safety reasons since the assignment in get_model_predicates() is implicit
                self._model_predicates = self.get_model_predicates()

            # helper-function for dict-comprehension
            def create_edgeless_digraph():
                '''
                Create a DiGraph instance with all model entities as nodes but no relationships
                '''
                graph = DiGraph()
                graph.add_nodes_from(self._model_entities)
                return graph

            # each key receives a graph with all entities as nodes but no edges (see function above)
            self._graph = {predicate:create_edgeless_digraph() for predicate in self._model_predicates}

            for triple in self.triples:
                if triple.part_of_model():
                    self._graph[triple.get_predicate()].add_edge(triple.get_subject(), triple.get_object())

        return self._graph

    def save(self, filepath: str) -> None:
        '''
        Save the TripleList as a json file.

        Args:
            filepath (str): path to the file to save the TripleList.
        '''
        if not filepath.endswith('.json'):
            raise ValueError('file must be a .json-file')
        with open(filepath,mode='w', encoding="utf-8") as f:
            f.write(self.model_dump_json())

    @classmethod
    def load(cls, filepath: str) -> Self:
        '''
        Loads existing triples from a json file, validates if the contents match the model's structure and returns a new TripleList instance.
        You need to specify the type-variable T since pydantic needs an implementation of AbstractTriple to validate the model.
        Example-Usage: TripleList[Triple].load('some_file')

        Args:
            filepath (str): path to the file to load the TripleList.

        Returns:
            TripleList[AbstractTriple]: the list of Triples in the json-file.
        '''
        if not filepath.endswith('.json'):
            raise ValueError('file must be a .json-file')
        with open(filepath,mode='r', encoding="utf-8") as f:
            loaded_model = f.read()
        return cls.model_validate_json(loaded_model)

    @classmethod
    def model_parametrized_name(cls, params: tuple[type[Any], ...]) -> str:
        # it is neccessary to overwrite this method because the apis cannot handle
        # a class title in the json-schema which contains []
        # docstring is copied from pydantic source
        """Compute the class name for parametrizations of generic classes.

        This method can be overridden to achieve a custom naming scheme for generic BaseModels.

        Args:
            params: Tuple of types of the class. Given a generic class
                `Model` with 2 type variables and a concrete model `Model[str, int]`,
                the value `(str, int)` would be passed to `params`.

        Returns:
            String representing the new class where `params` are passed to `cls` as type variables.

        Raises:
            TypeError: Raised when trying to generate concrete names for non-generic models.
        """
        model_title = super().model_parametrized_name(params)
        model_title = model_title.replace('[', '_')
        model_title = model_title.replace(']', '_')
        return model_title
