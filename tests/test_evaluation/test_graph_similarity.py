import pytest
from pytest_lazy_fixtures import lf

from networkx.classes import DiGraph

from src.evaluation.graph_similarity import GraphSimilarity
from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList

class ConcreteGraphSimilarity(GraphSimilarity):
    '''Concrete implementation of the abstract class GraphSimilarity. We cannot instantiate GraphSimilarity directly because
    some of its methods are not implemented. Therefore we provide a concrete implementation here for testing pruposes. This
    subclass does not do anything different compared to its mother-class so it can be used for testing purpses.
    '''

    def similarity(self, g1: DiGraph, g2: DiGraph) -> float:
        raise NotImplementedError


# fixtures
@pytest.fixture
def true_triple_list() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def triple_list1() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def triple_list2() -> TripleList[Triple]:
    triple1 = Triple(subject='Germany', predicate='within', object='Dresden')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='within', object='Germany')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def triple_list3() -> TripleList[Triple]:
    '''tests whether additional entities have influence on calculation (they should not)
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='disjoint', object='Bremen')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def triple_list4() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Elbe', predicate='crosses', object='Dresden')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def dist_dict_1() -> dict[str, float]:
    return {'within': 1/2, 'disjoint': 1/4}

@pytest.fixture
def dist_dict_2() -> dict[str, float]:
    return {'within': 1/2, 'disjoint': 1}

@pytest.fixture
def dist_dict_3() -> dict[str, float]:
    return {'within': 1/2, 'disjoint': 1/4, 'crosses': 1/2}

@pytest.fixture
def dist_dict_4() -> dict[str, float]:
    return {'within': 1/2}

@pytest.fixture
def dist_dict_5() -> dict[str, float]:
    return dict()

@pytest.fixture
def dist_dict_6() -> dict[str, float]:
    return {'crosses': 1/2}

# tests
@pytest.mark.parametrize('tc1,tc2,dist,expected', [(lf('true_triple_list'), lf('triple_list1'), lf('dist_dict_1'), 5/12),
                                          (lf('true_triple_list'), lf('triple_list1'), lf('dist_dict_2'), 2/3),
                                          (lf('true_triple_list'), lf('triple_list1'), lf('dist_dict_3'), 5/12),
                                          (lf('true_triple_list'), lf('triple_list1'), lf('dist_dict_4'), 1/3),
                                          (lf('true_triple_list'), lf('triple_list1'), lf('dist_dict_5'), 0),
                                          (lf('true_triple_list'), lf('triple_list1'), lf('dist_dict_6'), 0),
                                          (lf('true_triple_list'), lf('triple_list2'), lf('dist_dict_1'), 3/7),
                                          (lf('true_triple_list'), lf('triple_list2'), lf('dist_dict_2'), 9/14),
                                          (lf('true_triple_list'), lf('triple_list2'), lf('dist_dict_3'), 3/7),
                                          (lf('true_triple_list'), lf('triple_list2'), lf('dist_dict_4'), 5/14),
                                          (lf('true_triple_list'), lf('triple_list2'), lf('dist_dict_5'), 0),
                                          (lf('true_triple_list'), lf('triple_list2'), lf('dist_dict_6'), 0),
                                          (lf('true_triple_list'), lf('triple_list3'), lf('dist_dict_1'), 11/28),
                                          (lf('true_triple_list'), lf('triple_list3'), lf('dist_dict_2'), 5/7),
                                          (lf('true_triple_list'), lf('triple_list3'), lf('dist_dict_3'), 11/28),
                                          (lf('true_triple_list'), lf('triple_list3'), lf('dist_dict_4'), 2/7),
                                          (lf('true_triple_list'), lf('triple_list3'), lf('dist_dict_5'), 0),
                                          (lf('true_triple_list'), lf('triple_list3'), lf('dist_dict_6'), 0),
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_1'), 3/8),
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_2'), 1/2),
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_3'), 11/24),
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_4'), 1/3),
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_5'), 0),
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_6'), 1/12)])
def test_aggregate(tc1, tc2, dist, expected):
    my_graph_similarities = ConcreteGraphSimilarity()
    assert my_graph_similarities.aggregate(tc1, tc2, dist) == pytest.approx(expected)