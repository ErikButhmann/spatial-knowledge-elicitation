import pytest
from pytest_lazy_fixtures import lf
from copy import deepcopy

from networkx import DiGraph
from networkx.utils import graphs_equal

from src.evaluation.graph_similarity import DeltaCon
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_list import TripleList

# fixtures
@pytest.fixture
def graph1() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'A', 'B', 'C'})
    mygraph.add_edges_from([('A', 'B'), ('B', 'A'), ('B', 'C')])
    return mygraph

@pytest.fixture
def graph2() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'B', 'A', 'C'})
    mygraph.add_edges_from([('A', 'B'), ('B', 'A'), ('C', 'B'), ('A', 'C')])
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


@pytest.fixture
def triple_list1() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='disjoint', object='B')
    triple2 = Triple(subject='B', predicate='disjoint', object='A')
    triple3 = Triple(subject='B', predicate='disjoint', object='C')
    triple4 = Triple(subject='A', predicate='within', object='C')
    triple5 = Triple(subject='C', predicate='within', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def triple_list2() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='within', object='B')
    triple2 = Triple(subject='B', predicate='within', object='A')
    triple3 = Triple(subject='C', predicate='within', object='B')
    triple4 = Triple(subject='A', predicate='within', object='C')
    triple5 = Triple(subject='A', predicate='disjoint', object='C')
    triple6 = Triple(subject='C', predicate='disjoint', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5, triple6])

@pytest.fixture
def triple_list3() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='disjoint', object='B')
    triple2 = Triple(subject='B', predicate='disjoint', object='A')
    triple3 = Triple(subject='B', predicate='disjoint', object='C')
    triple4 = Triple(subject='A', predicate='crosses', object='C')
    triple5 = Triple(subject='C', predicate='crosses', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def triple_list4() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='crosses', object='C')
    triple2 = Triple(subject='C', predicate='crosses', object='C')
    return TripleList[Triple](triples=[triple1, triple2])

@pytest.fixture
def triple_list5() -> TripleList[Triple]:
    '''same as triple_list1. Checks that same models return 1.
    '''
    triple1 = Triple(subject='A', predicate='disjoint', object='B')
    triple2 = Triple(subject='B', predicate='disjoint', object='A')
    triple3 = Triple(subject='B', predicate='disjoint', object='C')
    triple4 = Triple(subject='A', predicate='within', object='C')
    triple5 = Triple(subject='C', predicate='within', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def triple_list6() -> TripleList[BoolTriple]:
    '''same as triple_list1 but uses BoolTriples with some triples marked as false.
    Should provide same results as triple_list1 since false Triples are not counted.
    '''
    triple1 = BoolTriple(triple=Triple(subject='A', predicate='disjoint', object='B'), truthful=True)
    triple2 = BoolTriple(triple=Triple(subject='B', predicate='disjoint', object='A'), truthful=True)
    triple3 = BoolTriple(triple=Triple(subject='B', predicate='disjoint', object='C'), truthful=True)
    triple4 = BoolTriple(triple=Triple(subject='A', predicate='within', object='C'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='C', predicate='within', object='C'), truthful=True)
    triple6 = BoolTriple(triple=Triple(subject='C', predicate='within', object='B'), truthful=False)
    triple7 = BoolTriple(triple=Triple(subject='C', predicate='disjoint', object='B'), truthful=False)
    return TripleList[BoolTriple](triples=[triple1, triple2, triple3, triple4, triple5, triple6, triple7])

@pytest.fixture
def triple_list7() -> TripleList[Triple]:
    '''test empty triple list
    '''
    return TripleList[Triple](triples=[])


# tests
@pytest.mark.parametrize('g1,g2,expected', [(lf('graph1'), lf('graph2'), 0.5822862489),
                                            (lf('graph1'), lf('graph1'), 1),
                                            (lf('graph2'), lf('graph1'), 0.5822862489),
                                            (lf('graph1'), lf('graph3'), 0.4933864134),
                                            (lf('graph3'), lf('graph1'), 0.4933864134),
                                            (lf('graph2'), lf('graph3'), 0.4790703096),
                                            (lf('graph3'), lf('graph2'), 0.4790703096),
                                            (lf('graph1'), lf('graph_edgeless'), 0.5098750753),
                                            (lf('graph_edgeless'), lf('graph1'), 0.5098750753),
                                            (lf('graph1'), lf('graph_nodeless'), 0.5098750753),
                                            (lf('graph_nodeless'), lf('graph1'), 0.5098750753)])
def test_similarity(g1,g2,expected):
    my_deltacon = DeltaCon()
    assert my_deltacon.similarity(g1, g2) == pytest.approx(expected)

@pytest.mark.parametrize('tc1,tc2,expected', [(lf('triple_list1'), lf('triple_list2'), {'within': 0.4790703096, 'disjoint': 0.4933864134}),
                                              (lf('triple_list2'), lf('triple_list1'), {'within': 0.4790703096, 'disjoint': 0.4933864134}),
                                              (lf('triple_list1'), lf('triple_list3'), {'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                                              (lf('triple_list3'), lf('triple_list1'), {'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                                              (lf('triple_list2'), lf('triple_list3'), {'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                                              (lf('triple_list4'), lf('triple_list1'), {'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                                              (lf('triple_list4'), lf('triple_list2'), {'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017}),
                                              (lf('triple_list1'), lf('triple_list5'), {'within': 1, 'disjoint': 1}),
                                              (lf('triple_list6'), lf('triple_list2'), {'within': 0.4790703096, 'disjoint': 0.4933864134}),
                                              (lf('triple_list2'), lf('triple_list6'), {'within': 0.4790703096, 'disjoint': 0.4933864134}),
                                              (lf('triple_list6'), lf('triple_list3'), {'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                                              (lf('triple_list3'), lf('triple_list6'), {'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                                              (lf('triple_list4'), lf('triple_list6'), {'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                                              (lf('triple_list6'), lf('triple_list5'), {'within': 1, 'disjoint': 1}),
                                              (lf('triple_list7'), lf('triple_list1'), {'within': 0.570148017, 'disjoint': 0.5098750753}),
                                              (lf('triple_list1'), lf('triple_list7'), {'within': 0.570148017, 'disjoint': 0.5098750753}),
                                              (lf('triple_list7'), lf('triple_list7'), {})])
def test_compare_models_relationships(tc1, tc2, expected):
    my_deltacon = DeltaCon()
    assert my_deltacon.compare_models(tc1, tc2).relationships == pytest.approx(expected)

@pytest.mark.parametrize('tc1,tc2,expected', [(lf('triple_list1'), lf('triple_list2'), 0.4855776295),
                                              (lf('triple_list2'), lf('triple_list1'), 0.4855776295),
                                              (lf('triple_list1'), lf('triple_list3'), 0.8280592374),
                                              (lf('triple_list3'), lf('triple_list1'), 0.8280592374),
                                              (lf('triple_list2'), lf('triple_list3'), 0.4952477317),
                                              (lf('triple_list4'), lf('triple_list1'), 0.5443167563),
                                              (lf('triple_list4'), lf('triple_list2'), 0.515136127),
                                              (lf('triple_list1'), lf('triple_list5'), 1),
                                              (lf('triple_list6'), lf('triple_list2'), 0.4855776295),
                                              (lf('triple_list2'), lf('triple_list6'), 0.4855776295),
                                              (lf('triple_list6'), lf('triple_list3'), 0.8280592374),
                                              (lf('triple_list3'), lf('triple_list6'), 0.8280592374),
                                              (lf('triple_list4'), lf('triple_list6'), 0.5443167563),
                                              (lf('triple_list6'), lf('triple_list5'), 1),
                                              (lf('triple_list7'), lf('triple_list1'), 0.533984252),
                                              (lf('triple_list1'), lf('triple_list7'), 0.533984252),
                                              (lf('triple_list7'), lf('triple_list7'), 1)])
def test_compare_models_overall(tc1, tc2, expected):
    my_deltacon = DeltaCon()
    assert my_deltacon.compare_models(tc1, tc2).overall == pytest.approx(expected)

def test_compare_models_no_mutation(triple_list1, triple_list2, triple_list3, triple_list5):
    '''running compare_models on different TripleContainers should not change the TripleContainers
    '''
    my_deltacon = DeltaCon()
    my_deltacon.compare_models(triple_list1, triple_list2)
    my_deltacon.compare_models(triple_list1, triple_list3)
    assert triple_list1.get_model_triples() == triple_list5.get_model_triples()

def test_compare_models_no_mutation_graphs(triple_list1, triple_list4):
    '''running compare_models should not change the TripleContainer's graph representation.
    This is especially important to test if there are less entities in one of the triple_lists
    '''
    my_deltacon = DeltaCon()
    crosses_graph = deepcopy(triple_list4.get_graph()['crosses'])
    my_deltacon.compare_models(triple_list1, triple_list4)
    assert graphs_equal(crosses_graph, triple_list4.get_graph()['crosses'])

def test_compare_models_same_results_relationships(triple_list1, triple_list2, triple_list3):
    '''running compare_models on different TripleContainers should not influence the results
    '''
    my_deltacon = DeltaCon()
    result_1 = my_deltacon.compare_models(triple_list1, triple_list2)
    my_deltacon.compare_models(triple_list1, triple_list3)
    result_2 = my_deltacon.compare_models(triple_list1, triple_list2)
    assert result_1.relationships == pytest.approx(result_2.relationships)

def test_compare_models_same_results_overall(triple_list1, triple_list2, triple_list3):
    '''running compare_models on different TripleContainers should not influence the results
    '''
    my_deltacon = DeltaCon()
    result_1 = my_deltacon.compare_models(triple_list1, triple_list2)
    my_deltacon.compare_models(triple_list1, triple_list3)
    result_2 = my_deltacon.compare_models(triple_list1, triple_list2)
    assert result_1.overall == pytest.approx(result_2.overall)

def test_correct_name(triple_list1, triple_list2):
    '''test if output has correct name
    '''
    my_deltacon = DeltaCon()
    assert my_deltacon.compare_models(triple_list1, triple_list2).eval_name == 'DeltaCon'
