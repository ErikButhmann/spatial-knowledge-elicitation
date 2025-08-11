from abc import ABC, abstractmethod
from typing import TypedDict, override
from collections.abc import Mapping
from copy import deepcopy

from src.evaluation.eval_report import EvalReport
from src.evaluation.interfaces import ModelEvaluation
from src.triple_structure.interfaces import TripleContainer, AbstractTriple
from src.triple_structure.triple_list import TripleList
from src.triple_structure.triple import Triple


class Statistics(ModelEvaluation, ABC):
    '''Implementation of the ModelEvaluation interface. Provides a skeleton algorithm to calculate different statistical metrics
    like accuracy or precision. For this purpose, subclasses have to implement the numerator and the denominator of such
    a calculation. Therefore, this class provides methods to get counts of true positives, true negatives, false positives, and
    false negatives.
    '''

    # TypedDict for stricter typing. This class is only used to provide a stricter return value for the following methods.
    class CountDict(TypedDict):
        overall: int
        relationships: Mapping[str, int]

    def _get_predicate_union[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> set[str]:
        '''Create the union of all predicates in truth and in test.
        This is a convenience function that can be called to reduce amount of code to write in other methods.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            set[str]:   the combined predicates
        '''
        return truth.get_model_predicates().union(test.get_model_predicates())

    def true_positives[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        '''Calculate number of True Positives using 'truth' as ground truth and 'test' as the prediction.
        Calculation is made for the whole TripleContainers (models) and for each predicate (relationship) separately.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting count of True Positives. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        # create a dict which' structure matches the CountDict type defined above
        # the relationships dict is created by iterating through the relationships of the true model and
        # comparing the sets of triples of the true and the test model for each predicate by calculating the length of the intersection
        # using _model_ methods to prevent the influence of false-flagged triples in evaluation
        # we have to use get_basic_triple so that triple sets can be compared correctly
        true_triple_set = {triple.get_basic_triple() for triple in truth.get_model_triples()} #type: ignore
        test_triple_set = {triple.get_basic_triple() for triple in test.get_model_triples()} #type: ignore

        relationship_values = {}
        for rel in truth.get_model_predicates():
            true_set = {triple.get_basic_triple() for triple in truth.get_model_triples_by_predicate()[rel]} #type: ignore
            test_set = {triple.get_basic_triple() for triple in test.get_model_triples_by_predicate().get(rel, set())} #type: ignore
            relationship_values[rel] = len(true_set.intersection(test_set))

        out_dict: Statistics.CountDict = {'overall': len(true_triple_set.intersection(test_triple_set)), 'relationships': relationship_values}
        return out_dict

    def true_negatives[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        '''Calculate number of True Negatives using 'truth' as ground truth and 'test' as the prediction.
        Calculation is made for the whole TripleContainers (models) and for each predicate (relationship) separately.
        Note that we assume that the amount of possible predictions has an upper bound. We use all possible combinations
        of truth's entities and predicates as a basis. Theorethically test could have entities and predicates that
        do not occur in the truth. Therefore, TN would be infinity since we had to count all possible combinations of all
        possible symbols. Since this is impossible, we use this approach as an approximation.
        Because of this, the TN value for predicates that do not occur in the ground truth is 0.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting count of True Negatives. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        # calculating amount of all possible combinations
        count_entities = len(truth.get_model_entities())
        count_entities_combi = count_entities**2 # combination possibilities for one predicate
        count_predicates = len(truth.get_model_predicates())

        # calculating count of trues which are all triples stated by the true model
        # this is equal to adding true positives and false negatives
        count_true_triples: Statistics.CountDict = {'overall': len(truth.get_model_triples()),
                               'relationships': {rel: len(truth.get_model_triples_by_predicate()[rel]) for rel in truth.get_model_predicates()}}

        # get false positive triples and remove those triples which entities or predicates are not in truth
        # our definition for TN accounts for the combinations of all entities and predicates, if test has predicates or
        # entities that are not in truth these will counted as FP. But this will alter TN in a negative way if we simply
        # substract the amount of FP from all possible combinations
        relationship_values = {}
        # using truth model predicates since we want to avoid additional predicates from test
        for rel in truth.get_model_predicates():
            # we return empty sets if the relationship does not exist in truth or test
            true_set = {triple.get_basic_triple() for triple in truth.get_model_triples_by_predicate().get(rel, set())} #type: ignore
            test_set = {triple.get_basic_triple() for triple in test.get_model_triples_by_predicate().get(rel, set())} #type: ignore
            diff_set = test_set.difference(true_set)
            # use only those triples which subject and object are part of the truth's entities
            relationship_values[rel] = len({triple for triple in diff_set if (triple.get_subject() in truth.get_model_entities() and triple.get_object() in truth.get_model_entities())}) # type:ignore
        # these false positive values are not the actual false positive values but a slightly altered version where we do not take into
        # account triples with entities or relationships that are not in truth
        count_false_positive: Statistics.CountDict = {'overall': sum(relationship_values.values()), 'relationships': relationship_values}

        # calculating true negatives which follows this formular: TN = All_Combis - True_Triples - False_Positives
        # this is done for the overall model and for each predicate
        # note, that we only use truth's model predicates. We do this, because TN are not defined for predicates that are not in truth
        return {'overall': (count_entities_combi*count_predicates) - count_true_triples['overall'] - count_false_positive['overall'],
                'relationships': {rel: count_entities_combi - count_true_triples['relationships'][rel] - count_false_positive['relationships'][rel] for rel in truth.get_model_predicates()}}
    
    def false_positives[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        '''Calculate number of False Positives using 'truth' as ground truth and 'test' as the prediction.
        Calculation is made for the whole TripleContainers (models) and for each predicate (relationship) separately.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting count of False Positives. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        # create a dict which' structure matches the CountDict type defined above
        # the relationships dict is created by iterating through the relationship union of truth and test
        # comparing the sets of triples of the true and the test model for each predicate by calculating the length of the difference (test - truth)
        # using _model_ methods to prevent the influence of false-flagged triples in evaluation
        # we have to use get_basic_triple so that triple sets can be compared correctly
        true_triple_set = {triple.get_basic_triple() for triple in truth.get_model_triples()} #type: ignore
        test_triple_set = {triple.get_basic_triple() for triple in test.get_model_triples()} #type: ignore

        relationship_values = {}
        for rel in self._get_predicate_union(truth, test):
            # we return empty sets if the relationship does not exist in truth or test
            true_set = {triple.get_basic_triple() for triple in truth.get_model_triples_by_predicate().get(rel, set())} #type: ignore
            test_set = {triple.get_basic_triple() for triple in test.get_model_triples_by_predicate().get(rel, set())} #type: ignore
            relationship_values[rel] = len(test_set.difference(true_set))

        out_dict: Statistics.CountDict = {'overall': len(test_triple_set.difference(true_triple_set)), 'relationships': relationship_values}
        return out_dict
    
    def false_negatives[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        '''Calculate number of False Negatives using 'truth' as ground truth and 'test' as the prediction.
        Calculation is made for the whole TripleContainers (models) and for each predicate (relationship) separately.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting count of False Negatives. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        # create a dict which' structure matches the CountDict type defined above
        # the relationships dict is created by iterating through the relationships of the true model and
        # comparing the sets of triples of the true and the test model for each predicate by calculating the length of the difference (truth - test)
        # using _model_ methods to prevent the influence of false-flagged triples in evaluation
        # we have to use get_basic_triple so that triple sets can be compared correctly
        true_triple_set = {triple.get_basic_triple() for triple in truth.get_model_triples()} #type: ignore
        test_triple_set = {triple.get_basic_triple() for triple in test.get_model_triples()} #type: ignore

        relationship_values = {}
        for rel in truth.get_model_predicates():
            true_set = {triple.get_basic_triple() for triple in truth.get_model_triples_by_predicate()[rel]} #type: ignore
            test_set = {triple.get_basic_triple() for triple in test.get_model_triples_by_predicate().get(rel, set())} #type: ignore
            relationship_values[rel] = len(true_set.difference(test_set))

        out_dict: Statistics.CountDict = {'overall': len(true_triple_set.difference(test_triple_set)), 'relationships': relationship_values}
        return out_dict

    @abstractmethod
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        '''Calculate the numerator for a statistical metric.

        This method is part of a Template Method. Subclasses must implement this method to flesh out the actual algorithm.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the relationship-values.
        '''
        ...

    @abstractmethod
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        '''Calculate the denominator for a statistical metric.

        This method is part of a Template Method. Subclasses must implement this method to flesh out the actual algorithm.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        ...

    @override
    def compare_models[T1: AbstractTriple, T2: AbstractTriple](self, tc1: TripleContainer[T1], tc2: TripleContainer[T2]) -> EvalReport:
        '''Compares two models of relationships between entities. This method provides the skeleton algorithm for specialized algorithms in the subclasses.
        It divides the results of the numerator method by the results of the denominator method.

        This method is part of a Strategy-pattern and a Template Method. Subclasses implement details of the formular to use for calculation.

        Args:
            tc1 (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            tc2 (TripleContainer[AbstractTriple]):  the model perceived as test. This model will be tested against the true model.

        Returns:
            EvalReport: Pydantic Model with the resulting values of the comparison. The model has three attributes: 'overall' provides a value 
                        for the comparison of both models in total. 'relationships' provides a dict that has a comparison-value for each relationship
                        (the keys in this dict). Often the overall-value will be the result of an aggregation of the single relationship-values.
                        Depending on the implementation the dict will contain all relationships / predicates from both input TripleContainers or
                        only the relationships / predicates from tc1 (the true model).
        '''
        # check if test model does not have more relationships and/or entities than the ground truth
        predicate_overhead = tc2.get_model_predicates().difference(tc1.get_model_predicates())
        entities_overhead = tc2.get_model_entities().difference(tc1.get_model_entities())

        if len(predicate_overhead) > 0 or len(entities_overhead) > 0:
            # make deep copy of test to prevent altering original test-model
            test_model_triples = deepcopy(tc2.get_model_triples_by_predicate())
            for pred in predicate_overhead:
                # remove all predicates which are not in truth
                del test_model_triples[pred]
            correct_triple_list = []
            for triple_set in test_model_triples.values():
                for triple in triple_set:
                    # remove all triples which have entities that are not in truth
                    # i.e. only add triples to new list which entities are not in the overhead
                    if not (triple.get_subject() in entities_overhead or triple.get_object() in entities_overhead):
                        # constructing completely new Triple ensures flexibility with future code changes in Triple or TripleList
                        correct_triple_list.append(Triple(subject=triple.get_subject(), predicate=triple.get_predicate(), object=triple.get_object()))
            # overwrite test triple list with shortened version
            tc2 = TripleList[Triple](triples= correct_triple_list) #type:ignore

        def divide(num:int, denom:int) -> float|None:
            '''Helper function which divides two values and returns None if division through zero occurs.
            '''
            try:
                return float(num/denom)
            except ZeroDivisionError:
                return None

        # maybe use numpy.multiply here instead of simple loops (could be better for performance)
        numerator_dict = self.numerator(tc1, tc2)
        denominator_dict = self.denominator(tc1, tc2)
        # the relationships dict is created by iterating through the relationships of the true model and
        # getting the numerator and denominator values for them
        rel_dict = {rel: divide(numerator_dict['relationships'][rel],denominator_dict['relationships'][rel]) for rel in tc1.get_model_predicates()}
        overall_value = divide(numerator_dict['overall'], denominator_dict['overall'])
        # out_dict: ModelEvaluation.EvalReport = {'overall': divide(numerator_dict['overall'], denominator_dict['overall']),
        #                                     'relationships': {rel: divide(numerator_dict['relationships'][rel],denominator_dict['relationships'][rel]) for rel in tc1.get_model_predicates()}}
        return EvalReport(eval_name=self.__class__.__name__, overall=overall_value, relationships=rel_dict)


class Accuracy(Statistics):
    '''Subclass of Statistics that implements the calculation of Accuracy. Implements the numerator and denominator method
    for this purpose. Accuracy-values can be calculated by using the compare_models method.

    Accuracy is defined as the ratio between the correct classified samples (Triples in our case) and the total amount of
    samples (i.e. the total number of possible combinations of entities and relationships). It can therefore give a good
    overview of the performance of a classifier (like an LLM). Accuracy is sensitive to imbalanced data. Therefore, be
    careful when comparing accuracy scores for different ground truth data.

    Reference:
        Tharwat, Alaa (2021): Classification assessment methods. In: ACI 17 (1), S. 168–192. DOI: 10.1016/j.aci.2018.08.003.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the numerator for Accuracy. This is done by adding True Positives and True Negatives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        true_positives = self.true_positives(truth, test)
        true_negatives = self.true_negatives(truth, test)
        out_dict: Statistics.CountDict = {'overall': true_positives['overall'] + true_negatives['overall'],
                                            'relationships': {rel: true_positives['relationships'][rel] + true_negatives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the denominator for Accuracy. This is done by calculating the amount of all possible combinations.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        true_positives = self.true_positives(truth, test)
        true_negatives = self.true_negatives(truth, test)
        false_positives = self.false_positives(truth, test)
        false_negatives = self.false_negatives(truth, test)
        # calculating amount of all possible combinations
        # count_entities = len(truth.get_model_entities())
        # count_entities_combi = count_entities**2 # combination possibilities for one predicate
        # count_predicates = len(truth.get_model_predicates())
        # out_dict: Statistics.CountDict = {'overall': count_predicates*count_entities_combi,
        #                                     'relationships': {rel: count_entities_combi for rel in truth.get_model_predicates()}}
        # return out_dict
        out_dict: Statistics.CountDict = {'overall': true_positives['overall'] + true_negatives['overall'] + false_positives['overall'] + false_negatives['overall'],
                                            'relationships': {rel: true_positives['relationships'][rel] + true_negatives['relationships'][rel] + false_positives['relationships'][rel] + false_negatives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict


class Precision(Statistics):
    '''Subclass of Statistics that implements the calculation of Precision (or Positive Prediction Value - PPV). Implements
    the numerator and denominator method for this purpose. Precision-values can be calculated by using the compare_models method.

    Precision is defined as the ratio between the correct classified positive samples (Triples that belong to ground truth and are returned by
    an LLM in our case) and the total amount of positive predicted samples (i.e. the total number of Triples seen as True by an LLM). It provides a good
    complement to accuracy since it shows if an LLM only returns many Triples resulting in high accuracy scores while causing a bad recognition
    of Negatives. Precision is sensitive to imbalanced data. Therefore, be careful when comparing Precision scores for different ground truth data.

    Reference:
        Tharwat, Alaa (2021): Classification assessment methods. In: ACI 17 (1), S. 168–192. DOI: 10.1016/j.aci.2018.08.003.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the numerator for Precision. This is done by calculating the amount of True Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        return self.true_positives(truth, test)

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the denominator for Precision. This is done by adding True Positives and False Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        true_positives = self.true_positives(truth, test)
        false_positives = self.false_positives(truth, test)
        out_dict: Statistics.CountDict = {'overall': true_positives['overall'] + false_positives['overall'],
                                            'relationships': {rel: true_positives['relationships'][rel] + false_positives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict


class Recall(Statistics):
    '''Subclass of Statistics that implements the calculation of Recall (True Positive Rate - TPR, hit rate, sensitivity). Implements the
    numerator and denominator method for this purpose. Recall-values can be calculated by using the compare_models method.

    Recall is defined as the ratio between the correct classified positive samples (Triples that belong to ground truth and are returned by
    an LLM in our case) and the total amount of positive samples (i.e. the total number of Triples in the ground truth model). It provides a good
    complement to accuracy since it can be described as the accuracy for positive samples. Recall is NOT sensitive to imbalanced data.

    Reference:
        Tharwat, Alaa (2021): Classification assessment methods. In: ACI 17 (1), S. 168–192. DOI: 10.1016/j.aci.2018.08.003.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the numerator for Recall. This is done by calculating the amount of True Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        return self.true_positives(truth, test)

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the denominator for Recall. This is done by adding True Positives and False Negatives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        true_positives = self.true_positives(truth, test)
        false_negatives = self.false_negatives(truth, test)
        out_dict: Statistics.CountDict = {'overall': true_positives['overall'] + false_negatives['overall'],
                                            'relationships': {rel: true_positives['relationships'][rel] + false_negatives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict


class TrueNegativeRate(Statistics):
    '''Subclass of Statistics that implements the calculation of the True Negative Rate (specificity, inverse recall). Implements the
    numerator and denominator method for this purpose. True Negative Rate-values can be calculated by using the compare_models method.

    The True Negative Rate is defined as the ratio between the correct classified negative samples (Triples that do not belong to ground truth and
    are not returned by an LLM in our case) and the total amount of negative samples (i.e. the total number of possible combinations of
    entities and relationships that are not in the ground truth model). It provides a good complement to accuracy since it can be described
    as the accuracy for negative samples. The True Negative Rate is NOT sensitive to imbalanced data.

    Reference:
        Tharwat, Alaa (2021): Classification assessment methods. In: ACI 17 (1), S. 168–192. DOI: 10.1016/j.aci.2018.08.003.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the numerator for the True Negative Rate. This is done by calculating the amount of True Negatives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        return self.true_negatives(truth, test)

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the denominator for the True Negative Rate. This is done by adding True Negatives and False Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        true_negatives = self.true_negatives(truth, test)
        false_positives = self.false_positives(truth, test)
        out_dict: Statistics.CountDict = {'overall': true_negatives['overall'] + false_positives['overall'],
                                            'relationships': {rel: true_negatives['relationships'][rel] + false_positives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict


class FalsePositiveRate(Statistics):
    '''Subclass of Statistics that implements the calculation of the False Positive Rate (false alarm rate - FAR, Fallout). Implements the
    numerator and denominator method for this purpose. False Positive Rate-values can be calculated by using the compare_models method.

    The False Positive Rate is defined as the ratio between the incorrectly classified negative samples (Triples that do not belong to
    ground truth but are returned by an LLM in our case) and the total amount of negative samples (i.e. the total number of possible
    combinations of entities and relationships that are not in the ground truth model). It provides a good complement to the True Negative
    Rate since it can be described as the proportion of negatives that were incorrectly classified. The False Positive Rate is NOT sensitive
    to imbalanced data.

    Reference:
        Tharwat, Alaa (2021): Classification assessment methods. In: ACI 17 (1), S. 168–192. DOI: 10.1016/j.aci.2018.08.003.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the numerator for the False Positive Rate. This is done by calculating the amount of False Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        return self.false_positives(truth, test)

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the denominator for the False Positive Rate. This is done by adding True Negatives and False Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        false_positives = self.false_positives(truth, test)
        true_negatives = self.true_negatives(truth, test)
        out_dict: Statistics.CountDict = {'overall': false_positives['overall'] + true_negatives['overall'],
                                            'relationships': {rel: false_positives['relationships'][rel] + true_negatives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict


class FalseNegativeRate(Statistics):
    '''Subclass of Statistics that implements the calculation of the False Negative Rate (miss rate). Implements the numerator and denominator method
    for this purpose. False Negative Rate-values can be calculated by using the compare_models method.

    The False Negative Rate is defined as the ratio between the incorrectly classified positive samples (Triples that do belong to
    ground truth but are not returned by an LLM in our case) and the total amount of positive samples (i.e. the total number of Triples
    in the ground truth model). It provides a good complement to recall since it can be described as the proportion of positives
    that were incorrectly classified. The False Negative Rate is NOT sensitive to imbalanced data.

    Reference:
        Tharwat, Alaa (2021): Classification assessment methods. In: ACI 17 (1), S. 168–192. DOI: 10.1016/j.aci.2018.08.003.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the numerator for the False Negative Rate. This is done by calculating the amount of False Negatives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the numerator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        return self.false_negatives(truth, test)

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> Statistics.CountDict:
        '''Calculate the denominator for the False Negative Rate. This is done by adding False Negatives and True Positives.

        This method is part of a Template Method. Its skeleton algorithm is defined in the Statistics-Superclass.

        Args:
            truth (TripleContainer[AbstractTriple]):  the model perceived as true. This model will be used to evaluate the test-model.
            test (TripleContainer[AbstractTriple]):   the model perceived as test. This model will be tested against the true model.

        Returns:
            dict[str, int|dict[str, int]]:  resulting values of the denominator calculation. The resulting dict has two entries: the 'overall'-key
                                            provides a value for the comparison of both models in total. The 'relationships'-key provides
                                            another dict that has a value for each relationship (the keys in this dict) of the
                                            true model. Often the overall-value will be the result of an aggregation of the single
                                            relationship-values.
        '''
        false_negatives = self.false_negatives(truth, test)
        true_positives = self.true_positives(truth, test)
        out_dict: Statistics.CountDict = {'overall': false_negatives['overall'] + true_positives['overall'],
                                            'relationships': {rel: false_negatives['relationships'][rel] + true_positives['relationships'][rel] for rel in truth.get_model_predicates()}}
        return out_dict
