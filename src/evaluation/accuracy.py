from src.evaluation.statistics import Statistics
from src.triple_structure.interfaces import AbstractTriple, TripleContainer

class Accuracy(Statistics):
    '''Subclass of Statistics that implements the calculation of Accuracy. Implements the numerator and denominator method
    for this purpose. Accuracy-values can be calculated by using the compare_models method.
    '''

    def numerator(self, truth: TripleContainer[AbstractTriple], test: TripleContainer[AbstractTriple]) -> Statistics.CountDict:
        '''Calculate the numerator for Accuracy. This is done by adding True Positives and True Negatives.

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
        true_positives = self.true_positives(truth, test)
        true_negatives = self.true_negatives(truth, test)
        out_dict: Statistics.CountDict = {'overall': true_positives['overall'] + true_negatives['overall'],
                                            'relationships': {rel: true_positives['relationships'][rel] + true_negatives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict

    def denominator(self, truth: TripleContainer[AbstractTriple], test: TripleContainer[AbstractTriple]) -> Statistics.CountDict:
        '''Calculate the denominator for Accuracy. This is done by calculating the amount of all possible combinations.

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
        # calculating amount of all possible combinations
        count_entities = len(truth.get_model_entities())
        count_entities_combi = count_entities**2 # combination possibilities for one predicate
        count_predicates = len(truth.get_model_predicates())
        out_dict: Statistics.CountDict = {'overall': count_predicates*count_entities_combi,
                                            'relationships': {rel: count_entities_combi for rel in truth.get_model_predicates()}}
        return out_dict
