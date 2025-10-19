import pytest
from pytest_lazy_fixtures import lf

from typing import override

from src.evaluation.constraint_consistency import ConstraintConsistency
from src.triple_structure.interfaces import AbstractTriple, TripleContainer
from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList

class ConcreteConstraintConsistency(ConstraintConsistency):
    '''Concrete Subclass of ConstraintConsistency. Needed to test methods of ConstraintConsistency that are not abstract. There are no meaningful implementations
    of the abstract methods in this Subclass either, but this class can be instantiated and therefore we can use it for testing ConstraintConsistency.
    '''

    def numerator[T1: AbstractTriple](self, violations: dict[str, int], model: TripleContainer[T1]) -> dict[str, int]:
        raise NotImplementedError

    def denominator[T1: AbstractTriple](self, violations: dict[str, int], model: TripleContainer[T1]) -> dict[str, int]:
        raise NotImplementedError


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
def expected_triple_list1() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs = {'within': {('Dresden', 'Germany'), ('Berlin', 'Germany')}, 'disjoint': {('Dresden', 'Berlin'), ('Berlin', 'Dresden')}, 'contains': {('Germany', 'Dresden'), ('Germany', 'Berlin')}}
    violations_dict = {'symmetry': {'disjoint (symmetry)': 0, 'touches (symmetry)': 0}, 'inverse': {'within contains (inverse)': 0, 'contains within (inverse)': 0}, 'transitive':{ 'within (transitive)': 0, 'contains (transitive)': 0}, 'exclusive': {'disjoint (excl)': 0, 'touches (excl)': 0}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}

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
def expected_triple_list2() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs = {'within': {('Dresden', 'Germany'), ('Berlin', 'Germany')}, 'disjoint': {('Dresden', 'Berlin')}, 'contains': {('Germany', 'Dresden')}}
    violations_dict = {'symmetry':{'disjoint (symmetry)': 1, 'touches (symmetry)': 0}, 'inverse':{'within contains (inverse)': 1, 'contains within (inverse)': 0}, 'transitive':{ 'within (transitive)': 0, 'contains (transitive)': 0}, 'exclusive': {'disjoint (excl)': 0, 'touches (excl)': 0}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}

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
def expected_triple_list3() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs = {'within': {('Dresden', 'Germany'), ('Dresden', 'Saxony'), ('Saxony', 'Germany'), ('Thuringia', 'Germany'), ('Erfurt', 'Thuringia')}, 'disjoint':set(), 'contains': set()}
    violations_dict = {'symmetry':{'disjoint (symmetry)': 0, 'touches (symmetry)': 0}, 'inverse':{'within contains (inverse)': 5, 'contains within (inverse)': 0}, 'transitive': {'within (transitive)': 1, 'contains (transitive)': 0}, 'exclusive': {'disjoint (excl)': 0, 'touches (excl)': 0}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}


@pytest.fixture
def input_triple_list4() -> TripleList[Triple]:
    '''empty triple list
    '''
    return TripleList[Triple](triples=[])

@pytest.fixture
def expected_triple_list4() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs: dict[str,set[tuple[str, str]]] = {'within': set(), 'disjoint': set(), 'contains': set()}
    violations_dict = {'symmetry': {'disjoint (symmetry)': 0, 'touches (symmetry)': 0}, 'inverse': {'within contains (inverse)': 0, 'contains within (inverse)': 0}, 'transitive':{ 'within (transitive)': 0, 'contains (transitive)': 0}, 'exclusive': {'disjoint (excl)': 0, 'touches (excl)': 0}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}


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
def expected_triple_list5() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs = {'within': {('Dresden', 'Germany'), ('Berlin', 'Germany'), ('Germany', 'Europe')}, 'disjoint': {('Dresden', 'Berlin')}, 'contains': {('Germany', 'Dresden')}}
    violations_dict = {'symmetry':{'disjoint (symmetry)': 1, 'touches (symmetry)': 0}, 'inverse':{'within contains (inverse)': 2, 'contains within (inverse)': 0}, 'transitive': {'within (transitive)': 2, 'contains (transitive)': 0}, 'exclusive': {'disjoint (excl)': 0, 'touches (excl)': 0}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}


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
def expected_triple_list6() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs = {'within': {('Berlin', 'Germany'), ('Germany', 'Europe')}, 'disjoint': {('Dresden', 'Berlin')}, 'contains': {('Germany', 'Dresden')}}
    violations_dict = {'symmetry':{'disjoint (symmetry)': 1, 'touches (symmetry)': 0}, 'inverse':{'within contains (inverse)': 2, 'contains within (inverse)': 1},'transitive':{ 'within (transitive)': 1, 'contains (transitive)': 0}, 'exclusive': {'disjoint (excl)': 0, 'touches (excl)': 0}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}


@pytest.fixture
def input_triple_list7() -> TripleList[Triple]:
    '''transitive violation for contains (not only within)
    symmetry violation for touches (not only disjoint)
    exclusiveness violation for touches and disjoint
    '''
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Europe', predicate='contains', object='Germany')
    triple5 = Triple(subject='Germany', predicate='within', object='Europe')
    triple6 = Triple(subject='Dresden', predicate='touches', object='Berlin')
    triple7 = Triple(subject='Germany', predicate='contains', object='Berlin')
    return TripleList[Triple](triples=[triple2, triple3, triple4, triple5, triple6, triple7])

@pytest.fixture
def expected_triple_list7() -> dict[str, dict[str,set[tuple[str, str]]] | dict[str, dict[str, int]]]:
    entity_pairs = {'within': {('Berlin', 'Germany'), ('Germany', 'Europe')}, 'disjoint': {('Dresden', 'Berlin')}, 'contains': {('Europe', 'Germany'), ('Germany', 'Berlin')}, 'touches': {('Dresden', 'Berlin')}}
    violations_dict = {'symmetry':{'disjoint (symmetry)': 1, 'touches (symmetry)': 1}, 'inverse':{'within contains (inverse)': 0, 'contains within (inverse)': 0},'transitive':{ 'within (transitive)': 1, 'contains (transitive)': 1}, 'exclusive': {'disjoint (excl)': 1, 'touches (excl)': 1}}
    return {'entity_pairs': entity_pairs, 'violations_dict': violations_dict}

# tests
@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_get_entity_pairs(test, expected):
    my_constraint_consistency = ConcreteConstraintConsistency(symmetric_relations=['disjoint', 'touches'],
                                                              transitive_relations=['within', 'contains'],
                                                              inverse_relations=[('within', 'contains'), ('contains', 'within')],
                                                              exclusive_relations=['disjoint', 'touches'])
    for relation in expected['entity_pairs'].keys():
        assert my_constraint_consistency._get_entity_pairs(test, relation) == expected['entity_pairs'][relation]

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_count_symmetric_violations(test, expected):
    my_constraint_consistency = ConcreteConstraintConsistency(symmetric_relations=['disjoint', 'touches'])
    assert my_constraint_consistency.count_symmetric_violations(test) == expected['violations_dict']['symmetry']

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_count_inverse_violations(test, expected):
    my_constraint_consistency = ConcreteConstraintConsistency(inverse_relations=[('within', 'contains'), ('contains', 'within')])
    assert my_constraint_consistency.count_inverse_violations(test) == expected['violations_dict']['inverse']

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_count_transitive_violations(test, expected):
    my_constraint_consistency = ConcreteConstraintConsistency(transitive_relations=['within', 'contains'])
    assert my_constraint_consistency.count_transitive_violations(test) == expected['violations_dict']['transitive']

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7'))])
def test_count_exclusiveness_violations(test, expected):
    my_constraint_consistency = ConcreteConstraintConsistency(exclusive_relations=['disjoint', 'touches'])
    assert my_constraint_consistency.count_exclusiveness_violations(test) == expected['violations_dict']['exclusive']
