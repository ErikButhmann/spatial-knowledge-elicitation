from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import override

from src.evaluation.interfaces import ModelConsistency
from src.triple_structure.interfaces import TripleContainer, AbstractTriple
from src.evaluation.eval_data_types import EvalReport

class ConstraintConsistency(ModelConsistency, ABC):
    '''Abstract class that provides a skeleton algorithm for calculating consistency based on constraints.
    This class is part of a Template Method. Its subclasses should implement the numerator and denominator method
    to provide logic how the actual measure should be calculated.

    The following calculations are based on:

    Li, Tao; Gupta, Vivek; Mehta, Maitrey; Srikumar, Vivek (2019): A Logic-Driven Framework for Consistency of Neural Models.
        In: Kentaro Inui, Jing Jiang, Vincent Ng und Xiaojun Wan (Hg.): Proceedings of the 2019 Conference on Empirical Methods
        in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP).
        2019 Conference on Empirical Methods in Natural Language Processing and 9th International Joint Conference on Natural
        Language Processing. Hong Kong, China, 03.11.-07.11.2019. Association for Computational Linguistics. Stroudsburg, PA, USA:
        Association for Computational Linguistics (ACL), S. 3924–3935.
    '''

    def __init__(self, symmetric_relations: Iterable[str] = [], transitive_relations: Iterable[str] = [], inverse_relations: Iterable[tuple[str, str]] = []) -> None:
        '''Consistency Measure. One has to provide relationships for each constraint type, otherwise no consistency can be calculated.

        Args:
            symmetric_relations (Iterable[str]):            relations that are symmetric ArB <-> BrA (e.g. disjoint)
            transitive_relations (Iterable[str]):           relations that are transitive ArB and BrC -> ArC (e.g. within)
            inverse_relations (Iterable[tuple[str, str]]):  pairs of relations which are invers A r1 B <-> B r2 A (e.g. within and contains)
        '''
        self.symmetric_relations = symmetric_relations
        self.transitive_relations = transitive_relations
        self.inverse_relations = inverse_relations

    def _get_entity_pairs[T1: AbstractTriple](self, model: TripleContainer[T1], relation: str) -> set[tuple[str, str]]:
        '''Helper method that returns the set of subject-object tuples for the given relation.

        Args:
            model (TripleContainer[AbstractTriple]):    the model to get the subjects and objects from
            relation (str):                             the relation to get the subject and objects for.
                                                        The relation must be present in model, otherwise a KeyError is thrown.

        Returns:
            (set[tuple[str, str]]): a set of tuples. Each tuple is a combination of subject and object that are related by the
                                    specified relation.
        '''
        return {(triple.get_subject(), triple.get_object()) for triple in model.get_model_triples_by_predicate().get(relation, set())}

    def count_symmetric_violations[T1: AbstractTriple](self, model: TripleContainer[T1]) -> int:
        '''Counts violations of the symmetric constraint in the given model. I.e. counts all cases where the following
        condition is not met: A rel B <-> B rel A where rel is a relationship specified as being symmetric when instantiating
        this method's class.

        Args:
            model (TripleContainer[AbstractTriple]):    the model to check for symmetric constraint violations

        Returns:
            (int): number of violations
        '''
        symmetric_entity_pairs = {rela: self._get_entity_pairs(model, rela) for rela in self.symmetric_relations}
        violations = 0
        for entity_pair_set in symmetric_entity_pairs.values():
            for entity_pair in entity_pair_set:
                if not (entity_pair[1], entity_pair[0]) in entity_pair_set:
                    violations +=1
        return violations

    def count_inverse_violations[T1: AbstractTriple](self, model: TripleContainer[T1]) -> int:
        '''Counts violations of the inverse constraint in the given model. I.e. counts all cases where the following
        condition is not met: A rel1 B <-> B rel2 A where rel1 and rel2 is a relationship-pair specified as being 
        inverse when instantiating this method's class.

        Args:
            model (TripleContainer[AbstractTriple]):    the model to check for inverse constraint violations

        Returns:
            (int): number of violations
        '''
        violations = 0
        for inverse_relation_pairs in self.inverse_relations:
            entity_pairs_A = self._get_entity_pairs(model, inverse_relation_pairs[0])
            entity_pairs_B = self._get_entity_pairs(model, inverse_relation_pairs[1])
            for entity_pair in entity_pairs_A:
                if not (entity_pair[1], entity_pair[0]) in entity_pairs_B:
                    violations +=1
            for entity_pair in entity_pairs_B:
                if not (entity_pair[1], entity_pair[0]) in entity_pairs_A:
                    violations +=1
        return violations

    def count_transitive_violations[T1: AbstractTriple](self, model: TripleContainer[T1]) -> int:
        '''Counts violations of the transitive constraint in the given model. I.e. counts all cases where the following
        condition is not met: A rel B and B rel C -> A rel C where rel is a relationship specified as being transitive
        when instantiating this method's class.

        Args:
            model (TripleContainer[AbstractTriple]):    the model to check for transitive constraint violations

        Returns:
            (int): number of violations
        '''
        violations = 0
        transitive_entity_pairs = {rela: self._get_entity_pairs(model, rela) for rela in self.transitive_relations}
        for entity_pair_set in transitive_entity_pairs.values():
            for entity_pair_A in entity_pair_set:
                for entity_pairB in entity_pair_set:
                    # we search for those entity pairs which have the object of entity pair A as subject
                    if entity_pair_A[1] == entity_pairB[0]:
                        # if there is no entity pair with the subject from pair A and the object from pair B
                        # we increase the violation count
                        if not (entity_pair_A[0], entity_pairB[1]) in entity_pair_set:
                            violations +=1
        return violations

    def aggregate[T1: AbstractTriple](self, model: TripleContainer[T1], numerator_result: dict[str, int], denominator_result: dict[str, int]) -> float:
        '''Aggregates results for different constraint types. This method can be overridden by subclasses if needed.
        Default behaviour sums up numerator values and denominator values and returns their quotient.

        Args:
            model (TripleContainer[AbstractTriple]):    the model to check for constraint inconsistencies (parameter is not evaluated in current state)
            numerator_result (dict[str, int]):          dictionary providing the numerator values for each constraint type (keys)
            denominator_result (dict[str, int]):        dictionary providing the denominator values for each constraint type (keys)

        Returns:
            (float):    the aggregated value
        '''
        return sum(numerator_result.values()) / sum(denominator_result.values())

    @abstractmethod
    def numerator[T1: AbstractTriple](self, violations: dict[str, int], model: TripleContainer[T1]) -> dict[str, int]:
        '''Calculate the numerator of a consistency metric. Must be overridden in subclasses.

        Args:
            violations (dict[str, int]):                dictionary with counts of constraint violations for different
                                                        constraint types (keys)
            model (TripleContainer[AbstractTriple]):    the model to calculate the numerator for

        Returns:
            (dict[str, int]): dictionary with numerator values for each constraint type (names should match names in violations dict)
        '''
        ...

    @abstractmethod
    def denominator[T1: AbstractTriple](self, violations: dict[str, int], model: TripleContainer[T1]) -> dict[str, int]:
        '''Calculate the denominator of a consistency metric. Must be overridden in subclasses.

        Args:
            violations (dict[str, int]):                dictionary with counts of constraint violations for different
                                                        constraint types (keys)
            model (TripleContainer[AbstractTriple]):    the model to calculate the denominator for

        Returns:
            (dict[str, int]): dictionary with denominator values for each constraint type (names should match names in violations dict)
        '''
        ...

    @override
    def calc_consistency[T1: AbstractTriple](self, model: TripleContainer[T1]) -> EvalReport:
        '''Calculates the consistency of a model of geospatial relationship knowledge using Constraint Consistency. These measures
        are based on the following paper:

        Li, Tao; Gupta, Vivek; Mehta, Maitrey; Srikumar, Vivek (2019): A Logic-Driven Framework for Consistency of Neural Models.
        In: Kentaro Inui, Jing Jiang, Vincent Ng und Xiaojun Wan (Hg.): Proceedings of the 2019 Conference on Empirical Methods
        in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP).
        2019 Conference on Empirical Methods in Natural Language Processing and 9th International Joint Conference on Natural
        Language Processing. Hong Kong, China, 03.11.-07.11.2019. Association for Computational Linguistics. Stroudsburg, PA, USA:
        Association for Computational Linguistics (ACL), S. 3924–3935.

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
        violations_dict = {'symmetry': self.count_symmetric_violations(model),
                           'inverse': self.count_inverse_violations(model),
                           'transitive': self.count_transitive_violations(model)}

        numerator_result = self.numerator(violations_dict, model)
        denominator_result = self.denominator(violations_dict, model)

        def divide(num:int, denom:int) -> float|None:
            '''Helper function which divides two values and returns None if division through zero occurs.
            '''
            try:
                return float(num/denom)
            except ZeroDivisionError:
                return None
        constraint_type_values = {constraint_name: divide(numerator_result[constraint_name], denominator_result[constraint_name]) for constraint_name in violations_dict.keys()}

        overall_value = self.aggregate(model, numerator_result, denominator_result)

        return EvalReport(eval_name=self.__class__.__name__, overall=overall_value, relationships=constraint_type_values)


class ConditionalViolation(ConstraintConsistency):
    '''Subclass of ConstraintConsistency that overrides the numerator and denominator methods to calculate the conditional violation tau.
    This metric is introduced in the following paper:

    Li, Tao; Gupta, Vivek; Mehta, Maitrey; Srikumar, Vivek (2019): A Logic-Driven Framework for Consistency of Neural Models.
        In: Kentaro Inui, Jing Jiang, Vincent Ng und Xiaojun Wan (Hg.): Proceedings of the 2019 Conference on Empirical Methods
        in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP).
        2019 Conference on Empirical Methods in Natural Language Processing and 9th International Joint Conference on Natural
        Language Processing. Hong Kong, China, 03.11.-07.11.2019. Association for Computational Linguistics. Stroudsburg, PA, USA:
        Association for Computational Linguistics (ACL), S. 3924–3935.
    '''

    @override
    def numerator[T1: AbstractTriple](self, violations: dict[str, int], model: TripleContainer[T1]) -> dict[str, int]:
        '''Calculate the numerator for the Conditional Violation tau. This is the count of violations for each constraint type.

        Args:
            violations (dict[str, int]):                dictionary with counts of constraint violations for different
                                                        constraint types (keys)
            model (TripleContainer[AbstractTriple]):    the model to calculate the numerator for

        Returns:
            (dict[str, int]): dictionary with numerator values for each constraint type (names should match names in violations dict)
        '''
        return violations

    @override
    def denominator[T1: AbstractTriple](self, violations: dict[str, int], model: TripleContainer[T1]) -> dict[str, int]:
        '''Calculate the denominator for the Conditional Violation tau. The calculation depends on the used constraint. This
        is because we can only count those triples for which the first part of the constraint is true. This can be complicated
        e.g. in the case of transitivity.

        Args:
            violations (dict[str, int]):                dictionary with counts of constraint violations for different
                                                        constraint types (keys)
            model (TripleContainer[AbstractTriple]):    the model to calculate the denominator for

        Returns:
            (dict[str, int]): dictionary with denominator values for each constraint type (names should match names in violations dict)
        '''
        # transitivity denominator has to count those cases where two triples exist ArB and BrC
        trans_denom = 0
        transitive_entity_pairs = {rela: self._get_entity_pairs(model, rela) for rela in self.transitive_relations}
        for entity_pair_set in transitive_entity_pairs.values():
            for entity_pair_A in entity_pair_set:
                for entity_pairB in entity_pair_set:
                    # we search for those entity pairs which have the object of entity pair A as subject
                    # we do not want to count those cases where the entity pairs are equal since these
                    # cases are ArA and ArA -> ArA which is trivially true
                    if entity_pair_A[1] == entity_pairB[0] and entity_pair_A != entity_pairB:
                        trans_denom += 1
        # if we interprete all triples of the repsective relationships as part of D, we have to take their number as denominator
        # names of constraints are hard-coded. This is a potential problem
        return {'symmetry': sum([len(model.get_model_triples_by_predicate().get(symm_rela, set())) for symm_rela in self.symmetric_relations]),
                'inverse': sum([len(model.get_model_triples_by_predicate().get(invers_rela[0], set())) + len(model.get_model_triples_by_predicate().get(invers_rela[1], set())) for invers_rela in self.inverse_relations]),
                'transitive': trans_denom}
