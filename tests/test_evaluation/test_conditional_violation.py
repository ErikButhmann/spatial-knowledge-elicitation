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
    return {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}

@pytest.fixture
def expected_triple_list1() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    denominator = {'disjoint (symmetry)': 2, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 2, 'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 2, 'touches (excl)': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=0, relationships={'disjoint (symmetry)': 0, 'touches (symmetry)': None, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': None, 'contains (transitive)': None, 'disjoint (excl)': 0, 'touches (excl)': None})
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
    return {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 1, 'contains within (inverse)': 0,'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}

@pytest.fixture
def expected_triple_list2() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 1, 'contains within (inverse)': 0,'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    denominator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 1,'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 1, 'touches (excl)': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=2/5, relationships={'disjoint (symmetry)': 1, 'touches (symmetry)': None, 'within contains (inverse)': 1/2, 'contains within (inverse)': 0, 'within (transitive)': None, 'contains (transitive)': None, 'disjoint (excl)': 0, 'touches (excl)': None})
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
    return {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 5, 'contains within (inverse)': 0, 'within (transitive)': 1, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}

@pytest.fixture
def expected_triple_list3() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 5, 'contains within (inverse)': 0, 'within (transitive)': 1, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    denominator = {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 5, 'contains within (inverse)': 0, 'within (transitive)': 2, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=6/7, relationships={'disjoint (symmetry)': None, 'touches (symmetry)': None, 'within contains (inverse)': 1, 'contains within (inverse)': None,'within (transitive)': 0.5, 'contains (transitive)': None, 'disjoint (excl)': None, 'touches (excl)': None})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


@pytest.fixture
def input_triple_list4() -> TripleList[Triple]:
    '''empty triple list
    '''
    return TripleList[Triple](triples=[])

@pytest.fixture
def violations_dict4() -> dict[str, int]:
    return {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 0, 'contains within (inverse)': 0,'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}

@pytest.fixture
def expected_triple_list4() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    denominator = {'disjoint (symmetry)': 0, 'touches (symmetry)': 0, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 0, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=None, relationships={'disjoint (symmetry)': None, 'touches (symmetry)': None, 'within contains (inverse)': None, 'contains within (inverse)': None, 'within (transitive)': None, 'contains (transitive)': None, 'disjoint (excl)': None, 'touches (excl)': None})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


@pytest.fixture
def input_triple_list5() -> TripleList[Triple]:
    '''violations for all constraint types
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Germany', predicate='contains', object='Dresden')
    triple5 = Triple(subject='Germany', predicate='within', object='Europe')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def violations_dict5() -> dict[str, int]:
    return {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 0,'within (transitive)': 2, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}

@pytest.fixture
def expected_triple_list5() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 0, 'within (transitive)': 2, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    denominator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 3, 'contains within (inverse)': 1,'within (transitive)': 2, 'contains (transitive)': 0, 'disjoint (excl)': 1, 'touches (excl)': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=5/8, relationships={'disjoint (symmetry)': 1, 'touches (symmetry)': None, 'within contains (inverse)': 2/3, 'contains within (inverse)': 0, 'within (transitive)': 1, 'contains (transitive)': None, 'disjoint (excl)': 0, 'touches (excl)': None})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


@pytest.fixture
def input_triple_list6() -> TripleList[Triple]:
    '''inverse violation for contains (not only within)
    '''
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Germany', predicate='contains', object='Dresden')
    triple5 = Triple(subject='Germany', predicate='within', object='Europe')
    return TripleList[Triple](triples=[triple2, triple3, triple4, triple5])

@pytest.fixture
def violations_dict6() -> dict[str, int]:
    return {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 1,'within (transitive)': 1, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}

@pytest.fixture
def expected_triple_list6() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 1, 'within (transitive)': 1, 'contains (transitive)': 0, 'disjoint (excl)': 0, 'touches (excl)': 0}
    denominator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 0, 'within contains (inverse)': 2, 'contains within (inverse)': 1,'within (transitive)': 1, 'contains (transitive)': 0, 'disjoint (excl)': 1, 'touches (excl)': 0}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=5/6, relationships={'disjoint (symmetry)': 1, 'touches (symmetry)': None, 'within contains (inverse)': 1, 'contains within (inverse)': 1, 'within (transitive)': 1, 'contains (transitive)': None, 'disjoint (excl)': 0, 'touches (excl)': None})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}


@pytest.fixture
def input_triple_list7() -> TripleList[Triple]:
    '''transitive violation for contains (not only within)
    symmetry violation for touches (not only disjoint)
    '''
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Europe', predicate='contains', object='Germany')
    triple5 = Triple(subject='Germany', predicate='within', object='Europe')
    triple6 = Triple(subject='Dresden', predicate='touches', object='Berlin')
    triple7 = Triple(subject='Germany', predicate='contains', object='Berlin')
    return TripleList[Triple](triples=[triple2, triple3, triple4, triple5, triple6, triple7])

@pytest.fixture
def violations_dict7() -> dict[str, int]:
    return {'disjoint (symmetry)': 1, 'touches (symmetry)': 1, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 1, 'contains (transitive)': 1, 'disjoint (excl)': 1, 'touches (excl)': 1}

@pytest.fixture
def expected_triple_list7() -> dict[str, EvalReport | dict[str, int]]:
    numerator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 1, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 1, 'contains (transitive)': 1, 'disjoint (excl)': 1, 'touches (excl)': 1}
    denominator = {'disjoint (symmetry)': 1, 'touches (symmetry)': 1, 'within contains (inverse)': 2, 'contains within (inverse)': 2,'within (transitive)': 1, 'contains (transitive)': 1, 'disjoint (excl)': 1, 'touches (excl)': 1}
    consistency = EvalReport(eval_name='ConditionalViolation', overall=6/10, relationships={'disjoint (symmetry)': 1, 'touches (symmetry)': 1, 'within contains (inverse)': 0, 'contains within (inverse)': 0, 'within (transitive)': 1, 'contains (transitive)': 1, 'disjoint (excl)': 1, 'touches (excl)': 1})
    return {'numerator': numerator, 'denominator': denominator, 'consistency': consistency}

# tests
@pytest.mark.parametrize('test_triple,test_violations,expected', [(lf('input_triple_list1'), lf('violations_dict1'), lf('expected_triple_list1')),
                                                                (lf('input_triple_list2'), lf('violations_dict2'), lf('expected_triple_list2')),
                                                                (lf('input_triple_list3'), lf('violations_dict3'), lf('expected_triple_list3')),
                                                                (lf('input_triple_list4'), lf('violations_dict4'), lf('expected_triple_list4')),
                                                                (lf('input_triple_list5'), lf('violations_dict5'), lf('expected_triple_list5')),
                                                                (lf('input_triple_list6'), lf('violations_dict6'), lf('expected_triple_list6')),
                                                                (lf('input_triple_list7'), lf('violations_dict7'), lf('expected_triple_list7'))])
def test_numerator(test_triple, test_violations, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'],
                                                    inverse_relations=[('within', 'contains'), ('contains', 'within')],
                                                    transitive_relations=['within', 'contains'],
                                                    exclusive_relations=['disjoint', 'touches'])
    assert my_conditional_violation.numerator(test_violations, test_triple) == expected['numerator']

@pytest.mark.parametrize('test_triple,test_violations,expected', [(lf('input_triple_list1'), lf('violations_dict1'), lf('expected_triple_list1')),
                                                                (lf('input_triple_list2'), lf('violations_dict2'), lf('expected_triple_list2')),
                                                                (lf('input_triple_list3'), lf('violations_dict3'), lf('expected_triple_list3')),
                                                                (lf('input_triple_list4'), lf('violations_dict4'), lf('expected_triple_list4')),
                                                                (lf('input_triple_list5'), lf('violations_dict5'), lf('expected_triple_list5')),
                                                                (lf('input_triple_list6'), lf('violations_dict6'), lf('expected_triple_list6')),
                                                                (lf('input_triple_list7'), lf('violations_dict7'), lf('expected_triple_list7'))])
def test_denominator(test_triple, test_violations, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'],
                                                    inverse_relations=[('within', 'contains'), ('contains', 'within')],
                                                    transitive_relations=['within', 'contains'],
                                                    exclusive_relations=['disjoint', 'touches'])
    assert my_conditional_violation.denominator(test_violations, test_triple) == expected['denominator']

@pytest.mark.parametrize('test_triple,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                                    (lf('input_triple_list2'), lf('expected_triple_list2')),
                                                    (lf('input_triple_list3'), lf('expected_triple_list3')),
                                                    (lf('input_triple_list4'), lf('expected_triple_list4')),
                                                    (lf('input_triple_list5'), lf('expected_triple_list5')),
                                                    (lf('input_triple_list6'), lf('expected_triple_list6')),
                                                    (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_calc_consistency_overall(test_triple, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'],
                                                    inverse_relations=[('within', 'contains'), ('contains', 'within')],
                                                    transitive_relations=['within', 'contains'],
                                                    exclusive_relations=['disjoint', 'touches'])
    assert my_conditional_violation.calc_consistency(test_triple).overall == pytest.approx(expected['consistency'].overall)

@pytest.mark.parametrize('test_triple,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                                    (lf('input_triple_list2'), lf('expected_triple_list2')),
                                                    (lf('input_triple_list3'), lf('expected_triple_list3')),
                                                    (lf('input_triple_list4'), lf('expected_triple_list4')),
                                                    (lf('input_triple_list5'), lf('expected_triple_list5')),
                                                    (lf('input_triple_list6'), lf('expected_triple_list6')),
                                                    (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_calc_consistency_relationships(test_triple, expected):
    my_conditional_violation = ConditionalViolation(symmetric_relations=['disjoint', 'touches'],
                                                    inverse_relations=[('within', 'contains'), ('contains', 'within')],
                                                    transitive_relations=['within', 'contains'],
                                                    exclusive_relations=['disjoint', 'touches'])
    assert my_conditional_violation.calc_consistency(test_triple).relationships == pytest.approx(expected['consistency'].relationships)
