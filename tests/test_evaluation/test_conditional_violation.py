import pytest
from pytest_lazy_fixtures import lf

from typing import override

from src.evaluation.constraint_consistency import ConditionalViolation
from src.evaluation.eval_data_types import EvalReport
from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList


# fixtures
@pytest.fixture
def input_triple_list1() -> TripleList[Triple]:
    '''There should be no constraint violations here
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Berlin', predicate='disjoint', object='Dresden')
    triple5 = Triple(subject='Germany', predicate='contains', object='Dresden')
    triple6 = Triple(subject='Germany', predicate='contains', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5, triple6])

@pytest.fixture
def violations_dict1() -> dict[str, int]:
    return {'symmetry': 0, 'inverse': 0, 'transitive': 0}

@pytest.fixture
def expected_triple_list1() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'symmetry': 0, 'inverse': 0, 'transitive': 0}
    denominator = {'symmetry': 2, 'inverse': 4, 'transitive': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=0, relationships={'symmetry': 0, 'inverse': 0, 'transitive': None})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


@pytest.fixture
def input_triple_list2() -> TripleList[Triple]:
    '''Some constraint violations for inverse and symmetry
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Germany', predicate='contains', object='Dresden')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def violations_dict2() -> dict[str, int]:
    return {'symmetry': 1, 'inverse': 1, 'transitive': 0}

@pytest.fixture
def expected_triple_list2() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'symmetry': 1, 'inverse': 1, 'transitive': 0}
    denominator = {'symmetry': 1, 'inverse': 3, 'transitive': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=0.5, relationships={'symmetry': 1, 'inverse': 1/3, 'transitive': None})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


@pytest.fixture
def input_triple_list3() -> TripleList[Triple]:
    '''Constraint violation only for transitivity and inverse (since there are no contains relations)
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Saxony')
    triple2 = Triple(subject='Saxony', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple4 = Triple(subject='Erfurt', predicate='within', object='Thuringia')
    triple5 = Triple(subject='Thuringia', predicate='within', object='Germany')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def violations_dict3() -> dict[str, int]:
    return {'symmetry': 0, 'inverse': 5, 'transitive': 1}

@pytest.fixture
def expected_triple_list3() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'symmetry': 0, 'inverse': 5, 'transitive': 1}
    denominator = {'symmetry': 0, 'inverse': 5, 'transitive': 2}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=6/7, relationships={'symmetry': None, 'inverse': 1, 'transitive': 0.5})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


# tests
@pytest.mark.parametrize('test_triple,test_violations,expected', [(lf('input_triple_list1'), lf('violations_dict1'), lf('expected_triple_list1')),
                                                                (lf('input_triple_list2'), lf('violations_dict2'), lf('expected_triple_list2')),
                                                                (lf('input_triple_list3'), lf('violations_dict3'), lf('expected_triple_list3'))])
def test_numerator(test_triple, test_violations, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'], inverse_relations=[('within', 'contains')], transitive_relations=['within', 'contains'])
    assert my_conditional_violation.numerator(test_violations, test_triple) == expected['numerator']

@pytest.mark.parametrize('test_triple,test_violations,expected', [(lf('input_triple_list1'), lf('violations_dict1'), lf('expected_triple_list1')),
                                                                (lf('input_triple_list2'), lf('violations_dict2'), lf('expected_triple_list2')),
                                                                (lf('input_triple_list3'), lf('violations_dict3'), lf('expected_triple_list3'))])
def test_denominator(test_triple, test_violations, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'], inverse_relations=[('within', 'contains')], transitive_relations=['within', 'contains'])
    assert my_conditional_violation.denominator(test_violations, test_triple) == expected['denominator']

@pytest.mark.parametrize('test_triple,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                                    (lf('input_triple_list2'), lf('expected_triple_list2')),
                                                    (lf('input_triple_list3'), lf('expected_triple_list3'))])
def test_calc_consistency_overall(test_triple, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'], inverse_relations=[('within', 'contains')], transitive_relations=['within', 'contains'])
    assert my_conditional_violation.calc_consistency(test_triple).overall == pytest.approx(expected['consistency'].overall)

@pytest.mark.parametrize('test_triple,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                                    (lf('input_triple_list2'), lf('expected_triple_list2')),
                                                    (lf('input_triple_list3'), lf('expected_triple_list3'))])
def test_calc_consistency_relationships(test_triple, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'], inverse_relations=[('within', 'contains')], transitive_relations=['within', 'contains'])
    assert my_conditional_violation.calc_consistency(test_triple).relationships == pytest.approx(expected['consistency'].relationships)
