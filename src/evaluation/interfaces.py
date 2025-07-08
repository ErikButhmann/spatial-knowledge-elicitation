from abc import ABC, abstractmethod
from typing import TypedDict
from collections.abc import Mapping

from src.triple_structure.interfaces import TripleContainer, AbstractTriple

class ModelEvaluation(ABC):
    '''Interface for model evaluation. Evaluation should be done for each relationship separately. In addition,
    the overall evaluation value should be stated.
    '''

    # TypedDict for stricter typing. This class is only used to provide a stricter return value for the following method
    class EvalDict(TypedDict):
        overall: float | None
        relationships: Mapping[str, float | None]

    @abstractmethod
    def compare_models(self, tc1: TripleContainer[AbstractTriple], tc2: TripleContainer[AbstractTriple]) -> EvalDict:
        '''Compares two models of relationships between entities.

        This method is part of a Strategy-pattern. Actual logic must be implemented by subclasses.

        Args:
            tc1 (TripleContainer[AbstractTriple]):  model of relationships between entities. For some implementations this is the true model.
            tc2 (TripleContainer[AbstractTriple]):  model of relationships between entities. For some implementations this is the test model, 
                                                    which will be tested against the true model (tc1).

        Returns:
            dict[str, float|dict[str, float]]:  resulting values of the comparison. The resulting dict has two entries: the 'overall'-key
                                                provides a value for the comparison of both models in total. The 'relationships'-key provides
                                                another dict that has a comparison-value for each relationship (the keys in this dict). Often
                                                the overall-value will be the result of an aggregation of the single relationship-values.
                                                Depending on the implementation the dict will contain all relationships / predicates from both
                                                input TripleContainers or only the relationships / predicates from tc1 (the true model).
        '''
        ...
