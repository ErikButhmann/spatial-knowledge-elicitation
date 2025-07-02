from src.evaluation.statistics import Statistics
from src.triple_structure.interfaces import AbstractTriple, TripleContainer

class Precision(Statistics):
    '''Subclass of Statistics that implements the calculation of Precision. Implements the numerator and denominator method
    for this purpose. Precision-values can be calculated by using the compare_models method.
    '''

    def numerator(self, truth: TripleContainer[AbstractTriple], test: TripleContainer[AbstractTriple]) -> Statistics.CountDict:
        '''Calculate the numerator for Precision. This is done by calculating the amount of True Positives.

        This method is part of a Template Method. Its skeletn algrithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):    the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):     the model to test against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            truth-model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        return self.true_positives(truth, test)

    def denominator(self, truth: TripleContainer[AbstractTriple], test: TripleContainer[AbstractTriple]) -> Statistics.CountDict:
        '''Calculate the denominator for Precision. This is done by adding True Positives and False Positives.

        This method is part of a Template Method. Its skeletn algrithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):    the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):     the model to test against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            truth-model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        true_positives = self.true_positives(truth, test)
        false_positives = self.false_positives(truth, test)
        out_dict: Statistics.CountDict = {'overall': true_positives['overall'] + false_positives['overall'],
                                            'relationships': {rel: true_positives['relationships'][rel] + false_positives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict
