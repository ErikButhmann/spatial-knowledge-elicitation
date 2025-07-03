from abc import ABC, abstractmethod
from typing import TypedDict

from src.triple_structure.interfaces import TripleContainer, AbstractTriple

class ModelEvaluation(ABC):
    '''Interface for model evaluation. Evaluation should be done for each relationship separately. In addition,
    the overall evaluation value should be stated.
    '''

    # TypedDict for stricter typing. This class is only used to provide a stricter return value for the following method
    class EvalDict(TypedDict):
        overall: float | None
        relationships: dict[str, float | None]

    @abstractmethod
    def compare_models(self, truth: TripleContainer[AbstractTriple], test: TripleContainer[AbstractTriple]) -> EvalDict:
        '''Compares two models of relationships between entities.

        This method is part of a Strategy-pattern. Actual logic must be implemented by subclasses.

        Args:
            truth (TripleContainer[AbstractTriple]):    the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):     the model to test against the true model.

        Returns:
            dict[str, float|dict[str, float]]:  resulting values of the comparison. The resulting dict has two entries: the 'overall'-key
                                                provides a value for the comparison of both models in total. The 'relationships'-key provides
                                                another dict that has a comparison-value for each relationship (the keys in this dict) of the
                                                truth-model. Often the overall-value will be the result of an aggregation of the single
                                                relationship-values.
        '''
        ...
