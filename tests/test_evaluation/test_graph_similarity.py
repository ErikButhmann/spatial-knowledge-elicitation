import pytest
from pytest_lazy_fixtures import lf
from copy import deepcopy

from networkx.classes import DiGraph

from src.evaluation.graph_similarity import GraphSimilarity
from src.triple_structure.triple import BoolTriple, Triple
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
def triple_list5() -> TripleList[BoolTriple]:
    '''testing behaviour if there are false Triples. The resulting true triple list is equal to triple_list2
    and should have the same results since we only compare true
    '''
    triple1 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Dresden'), truthful=True)
    triple2 = BoolTriple(triple=Triple(subject='Berlin', predicate='within', object='Germany'), truthful=True)
    triple3 = BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Berlin'), truthful=True)
    triple4 = BoolTriple(triple=Triple(subject='Dresden', predicate='within', object='Germany'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Berlin'), truthful=False)
    triple6 = BoolTriple(triple=Triple(subject='Berlin', predicate='disjoint', object='Germany'), truthful=False)
    return TripleList[BoolTriple](triples=[triple1, triple2, triple3, triple4, triple5, triple6])

@pytest.fixture
def triple_list6() -> TripleList[Triple]:
    '''test empty triple list
    '''
    return TripleList[Triple](triples=[])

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

@pytest.fixture
def graph1() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'A', 'B', 'C'})
    mygraph.add_edges_from([('A', 'B'), ('B', 'A'), ('B', 'C')])
    return mygraph

@pytest.fixture
def graph2() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'A', 'C', 'D'})
    mygraph.add_edges_from([('C', 'C'), ('A', 'C')])
    return mygraph

@pytest.fixture
def graph3() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'A', 'C'})
    mygraph.add_edges_from([('C', 'C'), ('A', 'C')])
    return mygraph

@pytest.fixture
def graph_edgeless() -> DiGraph:
    '''graph without any edges
    '''
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'A', 'C', 'B'})
    return mygraph

@pytest.fixture
def graph_nodeless() -> DiGraph:
    '''graph without any nodes
    '''
    mygraph: DiGraph = DiGraph()
    return mygraph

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
                                          (lf('true_triple_list'), lf('triple_list4'), lf('dist_dict_6'), 1/12),
                                          (lf('true_triple_list'), lf('triple_list5'), lf('dist_dict_1'), 3/7),
                                          (lf('true_triple_list'), lf('triple_list5'), lf('dist_dict_2'), 9/14),
                                          (lf('true_triple_list'), lf('triple_list5'), lf('dist_dict_3'), 3/7),
                                          (lf('true_triple_list'), lf('triple_list5'), lf('dist_dict_4'), 5/14),
                                          (lf('true_triple_list'), lf('triple_list5'), lf('dist_dict_5'), 0),
                                          (lf('true_triple_list'), lf('triple_list5'), lf('dist_dict_6'), 0),
                                          (lf('true_triple_list'), lf('triple_list6'), lf('dist_dict_1'), 5/12),
                                          (lf('true_triple_list'), lf('triple_list6'), lf('dist_dict_2'), 2/3),
                                          (lf('true_triple_list'), lf('triple_list6'), lf('dist_dict_3'), 5/12),
                                          (lf('true_triple_list'), lf('triple_list6'), lf('dist_dict_4'), 1/3),
                                          (lf('true_triple_list'), lf('triple_list6'), lf('dist_dict_5'), 0),
                                          (lf('true_triple_list'), lf('triple_list6'), lf('dist_dict_6'), 0),])
def test_aggregate(tc1, tc2, dist, expected):
    my_graph_similarities = ConcreteGraphSimilarity()
    assert my_graph_similarities.aggregate(tc1, tc2, dist) == pytest.approx(expected)

@pytest.mark.parametrize('g1,g2', [(lf('graph1'), lf('graph2')),
                                   (lf('graph2'), lf('graph1')),
                                   (lf('graph1'), lf('graph3')),
                                   (lf('graph1'), lf('graph_edgeless')),
                                   (lf('graph2'), lf('graph3')),
                                   (lf('graph2'), lf('graph_edgeless')),
                                   (lf('graph3'), lf('graph_edgeless')),
                                   (lf('graph1'), lf('graph_nodeless')),
                                   (lf('graph2'), lf('graph_nodeless')),
                                   (lf('graph3'), lf('graph_nodeless')),])
def test_enforce_same_node_set(g1,g2):
    '''test that both graphs have the same nodes after function call
    '''
    my_graph_similarities = ConcreteGraphSimilarity()
    ng1, ng2 = my_graph_similarities.enforce_same_node_set(g1, g2)
    assert ng1.nodes == ng2.nodes

@pytest.mark.parametrize('g1,g2', [(lf('graph1'), lf('graph2')),
                                   (lf('graph2'), lf('graph1')),
                                   (lf('graph1'), lf('graph3')),
                                   (lf('graph1'), lf('graph_edgeless')),
                                   (lf('graph2'), lf('graph3')),
                                   (lf('graph2'), lf('graph_edgeless')),
                                   (lf('graph3'), lf('graph_edgeless')),
                                   (lf('graph1'), lf('graph_nodeless')),
                                   (lf('graph2'), lf('graph_nodeless')),
                                   (lf('graph3'), lf('graph_nodeless')),])
def test_enforce_same_node_set_increase_number(g1,g2):
    '''test that both resulting graphs have node sets which equal the union of the node sets from the input graphs
    '''
    my_graph_similarities = ConcreteGraphSimilarity()
    expected_node_set = deepcopy(g1.nodes | g2.nodes)
    ng1, ng2 = my_graph_similarities.enforce_same_node_set(g1, g2)
    assert set(ng1.nodes) == expected_node_set
    assert set(ng2.nodes) == expected_node_set

@pytest.mark.parametrize('g1,g2', [(lf('graph1'), lf('graph2')),
                                   (lf('graph2'), lf('graph1')),
                                   (lf('graph3'), lf('graph2')),
                                   (lf('graph2'), lf('graph_edgeless')),
                                   (lf('graph3'), lf('graph_edgeless'))])
def test_enforce_same_node_set_no_mutation_g1(g1,g2):
    '''test that input graphs g1 are not mutated
    '''
    my_graph_similarities = ConcreteGraphSimilarity()
    ng1, ng2 = my_graph_similarities.enforce_same_node_set(g1, g2)
    assert ng1.nodes != g1.nodes

@pytest.mark.parametrize('g1,g2', [(lf('graph1'), lf('graph2')),
                                   (lf('graph2'), lf('graph1')),
                                   (lf('graph2'), lf('graph3')),
                                   (lf('graph2'), lf('graph_edgeless')),
                                   (lf('graph_edgeless'), lf('graph3')),
                                   (lf('graph1'), lf('graph_nodeless')),
                                   (lf('graph2'), lf('graph_nodeless')),
                                   (lf('graph3'), lf('graph_nodeless'))])
def test_enforce_same_node_set_no_mutation_g2(g1,g2):
    '''test that input graphs g2 are not mutated
    '''
    my_graph_similarities = ConcreteGraphSimilarity()
    ng1, ng2 = my_graph_similarities.enforce_same_node_set(g1, g2)
    assert ng2.nodes != g2.nodes

@pytest.mark.parametrize('g1,g2', [(lf('graph1'), lf('graph3')),
                                   (lf('graph1'), lf('graph_edgeless')),
                                   (lf('graph2'), lf('graph3')),
                                   (lf('graph1'), lf('graph_nodeless')),
                                   (lf('graph2'), lf('graph_nodeless')),
                                   (lf('graph3'), lf('graph_nodeless'))])
def test_enforce_same_node_set_no_copy_g1(g1,g2):
    '''test that references are returned if no change of nodes is neccessary
    '''
    my_graph_similarities = ConcreteGraphSimilarity()
    ng1, ng2 = my_graph_similarities.enforce_same_node_set(g1, g2)
    assert ng1 is g1

@pytest.mark.parametrize('g1,g2', [(lf('graph3'), lf('graph1')),
                                   (lf('graph_edgeless'), lf('graph1')),
                                   (lf('graph3'), lf('graph2'))])
def test_enforce_same_node_set_no_copy_g2(g1,g2):
    '''test that references are returned if no change of nodes is neccessary
    '''
    my_graph_similarities = ConcreteGraphSimilarity()
    ng1, ng2 = my_graph_similarities.enforce_same_node_set(g1, g2)
    assert ng2 is g2