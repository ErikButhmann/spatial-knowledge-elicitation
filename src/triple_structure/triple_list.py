from pydantic import Field
from networkx import DiGraph

from src.triple_structure.interfaces import TripleContainer, AbstractTriple

class TripleList[T: AbstractTriple](TripleContainer[T]):
    '''
    Implementation of a spatial relationship model using a list of triples. The triples must be an implementation of AbstractTriple.
    '''

    triples: list[T] = Field(frozen=True)

    # private attributes for speeding up retrieval of sets
    # these attributes are not considered as Fields and therefore not part of the pydantic model
    _model_entities: set[str] = set()
    _model_predicates: set[str] = set()
    _graph: dict[str, DiGraph] = dict()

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

    def get_model_predicates(self) -> set[str]:
        '''
        Get the names of the predicates from triples that are marked as belonging to the model.

        Returns:
            set[str]: names of the predicates.
        '''
        if not self._model_predicates:
            self._model_predicates = {triple.get_predicate() for triple in self.triples if triple.part_of_model()}
        return self._model_predicates

    def get_all_predicates(self) -> set[str]:
        '''
        Get the names of the predicates from all triples.

        Returns:
            set[str]: names of the predicates.
        '''
        return {triple.get_predicate() for triple in self.triples}

    def get_model_triples(self) -> set[T]:
        '''
        Get the triples which belong to the model.

        Returns:
            set[T: AbstractTriple]: the triples.
        '''
        return {triple for triple in self.triples if triple.part_of_model()} # type: ignore
        #(pylance does not recognize set comprehension correctly and frozen triples are hashable)

    def get_all_triples(self) -> set[T]:
        '''
        Get all triples of the model.

        Returns:
            set[T: AbstractTriple]: the triples.
        '''
        return {triple for triple in self.triples} # type: ignore
        # (pylance does not recognize set comprehension correctly and frozen triples are hashable)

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
