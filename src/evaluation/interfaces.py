from abc import ABC, abstractmethod

from src.triple_structure.interfaces import TripleContainer, AbstractTriple
from src.evaluation.eval_data_types import EvalReport

class ModelComparison(ABC):
    '''Interface for model evaluation by comparison. Evaluation should be done for each relationship separately. In addition,
    the overall evaluation value should be stated.
    '''


    @abstractmethod
    def compare_models[T1: AbstractTriple, T2: AbstractTriple](self, tc1: TripleContainer[T1], tc2: TripleContainer[T2]) -> EvalReport:
        '''Compares two models of relationships between entities.

        This method is part of a Strategy-pattern. Actual logic must be implemented by subclasses.

        Args:
            tc1 (TripleContainer[AbstractTriple]):  model of relationships between entities. For some implementations this is the true model.
            tc2 (TripleContainer[AbstractTriple]):  model of relationships between entities. For some implementations this is the test model, 
                                                    which will be tested against the true model (tc1).

        Returns:
            EvalReport: Pydantic Model with the resulting values of the comparison. The model has three attributes: 'overall' provides a value 
                        for the comparison of both models in total. 'relationships' provides a dict that has a comparison-value for each relationship
                        (the keys in this dict). Often the overall-value will be the result of an aggregation of the single relationship-values.
                        Depending on the implementation the dict will contain all relationships / predicates from both input TripleContainers or
                        only the relationships / predicates from tc1 (the true model). 'eval_name' provides the name of the evaluation technique used for the
                        associated results.
        '''
        ...


class ModelConsistency(ABC):

    @abstractmethod
    def calc_consistency[T1: AbstractTriple](self, model: TripleContainer[T1]) -> EvalReport:
        '''Calculates the consistency of a model of geospatial relationship knowledge.

        Args:
            model (TripleContainer[AbstractTriple]):    the model of geospatial relationship knowledge to calculate consistency for

        Returns:
            EvalReport: Pydantic Model with the resulting values of the consistency calculation. The model has three attributes: 'overall' provides a value 
                        for the comparison of both models in total. 'relationships' provides a dict that has a comparison-value for each relationship
                        (the keys in this dict). Often the overall-value will be the result of an aggregation of the single relationship-values.
                        Depending on the implementation the dict will contain all relationships / predicates from both input TripleContainers or
                        only the relationships / predicates from tc1 (the true model). 'eval_name' provides the name of the evaluation technique used for the
                        associated results.
        '''
        ...
