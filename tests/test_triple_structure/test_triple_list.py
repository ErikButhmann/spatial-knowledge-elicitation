import pytest
from pytest_lazy_fixtures import lf

from re import fullmatch

from networkx import DiGraph
from networkx.utils.misc import graphs_equal

from src.triple_structure.triple import Triple
from src.triple_structure.triple import BoolTriple
from src.triple_structure.triple_list import TripleList

# fixtures
@pytest.fixture
def triple1() -> Triple:
    return Triple(subject='Dresden', predicate='within', object='Germany')

@pytest.fixture
def triple2() -> Triple:
    return Triple(subject='Berlin', predicate='within', object='Germany')

@pytest.fixture
def triple3() -> Triple:
    return Triple(subject='Dresden', predicate='disjoint', object='Berlin')

@pytest.fixture
def triple4() -> Triple:
    return Triple(subject='Elbe', predicate='crosses', object='Hamburg')

@pytest.fixture
def bool_triple1(triple1) -> BoolTriple:
    return BoolTriple(triple=triple1, truthful=True)

@pytest.fixture
def bool_triple2(triple2) -> BoolTriple:
    return BoolTriple(triple=triple2, truthful=True)

@pytest.fixture
def bool_triple3(triple3) -> BoolTriple:
    return BoolTriple(triple=triple3, truthful=True)

@pytest.fixture
def bool_triple4() -> BoolTriple:
    return BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Saxony'), truthful=False)

@pytest.fixture
def bool_triple5() -> BoolTriple:
    return BoolTriple(triple=Triple(subject='Dresden', predicate='crosses', object='Saxony'), truthful=False)

@pytest.fixture
def triple_list(triple1, triple2, triple3) -> TripleList[Triple]:
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def triple_list2(triple1, triple2, triple3, triple4) -> TripleList[Triple]:
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def bool_triple_list(bool_triple1, bool_triple2, bool_triple3, bool_triple4, bool_triple5) -> TripleList[BoolTriple]:
    return TripleList[BoolTriple](triples=[bool_triple1, bool_triple2, bool_triple3, bool_triple4, bool_triple5])

@pytest.fixture
def graph_within() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'Dresden', 'Germany', 'Berlin'})
    mygraph.add_edges_from([('Dresden', 'Germany'), ('Berlin', 'Germany')])
    return mygraph

@pytest.fixture
def graph_disjoint() -> DiGraph:
    mygraph: DiGraph = DiGraph()
    mygraph.add_nodes_from({'Dresden', 'Germany', 'Berlin'})
    mygraph.add_edge('Dresden', 'Berlin')
    return mygraph

@pytest.fixture
def file_content_triple_list() -> str:
    return '{"triples":[{"subject":"Dresden","predicate":"within","object":"Germany"},{"subject":"Berlin","predicate":"within","object":"Germany"},{"subject":"Dresden","predicate":"disjoint","object":"Berlin"}]}'

@pytest.fixture
def file_content_bool_triple_list() -> str:
    return '{"triples":[{"triple":{"subject":"Dresden","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Berlin","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Berlin"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Saxony"},"truthful":false},{"triple":{"subject":"Dresden","predicate":"crosses","object":"Saxony"},"truthful":false}]}'

# tests
@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), {'Dresden', 'Germany', 'Berlin'}), (lf('bool_triple_list'), {'Dresden', 'Germany', 'Berlin'})])
def test_get_model_entities(test_value, expected):
    assert test_value.get_model_entities() == expected

@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), {'Dresden', 'Germany', 'Berlin'}), (lf('bool_triple_list'), {'Dresden', 'Germany', 'Berlin'})])
def test_get_model_entities_cached(test_value, expected, triple_list2):
    # testing if second invocation returns same result (testing other branch of if-condition)
    test_value.get_model_entities()
    # testing if entities are saved for the instance and not the class
    # if everything is correct, calling .get_model_entities() on another instance should not change anything
    triple_list2.get_model_entities()
    assert test_value.get_model_entities() == expected

@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), {'Dresden', 'Germany', 'Berlin'}), (lf('bool_triple_list'), {'Dresden', 'Germany', 'Berlin', 'Saxony'})])
def test_get_all_entities(test_value, expected):
    assert test_value.get_all_entities() == expected

@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), {'within', 'disjoint'}), (lf('bool_triple_list'), {'within', 'disjoint'})])
def test_get_model_predicates(test_value, expected):
    assert test_value.get_model_predicates() == expected

@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), {'within', 'disjoint'}), (lf('bool_triple_list'), {'within', 'disjoint'})])
def test_get_model_predicates_cached(test_value, expected, triple_list2):
    # testing if second invocation returns same result (testing other branch of if-condition)
    test_value.get_model_predicates()
    # testing if predicates are saved for the instance and not the class
    # if everything is correct, calling .get_model_predicates() on another instance should not change anything
    triple_list2.get_model_predicates()
    assert test_value.get_model_predicates() == expected

@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), {'within', 'disjoint'}), (lf('bool_triple_list'), {'within', 'disjoint', 'crosses'})])
def test_get_all_predicates(test_value, expected):
    assert test_value.get_all_predicates() == expected

@pytest.mark.parametrize('test_value,expected',
        [(lf('triple_list'), {lf('triple1'), lf('triple2'), lf('triple3')}),
          (lf('bool_triple_list'), {lf('bool_triple1'), lf('bool_triple2'), lf('bool_triple3')})])
def test_get_model_triples(test_value, expected):
    assert test_value.get_model_triples() == expected

@pytest.mark.parametrize('test_value,expected',
        [(lf('triple_list'), {lf('triple1'), lf('triple2'), lf('triple3')}),
          (lf('bool_triple_list'), {lf('bool_triple1'), lf('bool_triple2'), lf('bool_triple3')})])
def test_get_model_triples_cached(test_value, expected, triple_list2):
    # testing if second invocation returns same result (testing other branch of if-condition)
    test_value.get_model_triples()
    # testing if triples are saved for the instance and not the class
    # if everything is correct, calling .get_model_triples() on another instance should not change anything
    triple_list2.get_model_triples()
    assert test_value.get_model_triples() == expected

@pytest.mark.parametrize('test_value,expected', [
    (lf('triple_list'),
        {lf('triple1'), lf('triple2'), lf('triple3')}),
    (lf('bool_triple_list'),
        {lf('bool_triple1'), lf('bool_triple2'), lf('bool_triple3'), lf('bool_triple4'), lf('bool_triple5')})])
def test_get_all_triples(test_value, expected):
    assert test_value.get_all_triples() == expected

@pytest.mark.parametrize('test_value,expected',
        [(lf('triple_list'), {'within': {lf('triple1'), lf('triple2')}, 'disjoint': {lf('triple3')}}),
          (lf('bool_triple_list'), {'within': {lf('bool_triple1'), lf('bool_triple2')}, 'disjoint': {lf('bool_triple3')}})])
def test_get_model_triples_by_predicate(test_value, expected):
    assert test_value.get_model_triples_by_predicate() == expected

@pytest.mark.parametrize('test_value,expected',
        [(lf('triple_list'), {'within': {lf('triple1'), lf('triple2')}, 'disjoint': {lf('triple3')}}),
          (lf('bool_triple_list'), {'within': {lf('bool_triple1'), lf('bool_triple2')}, 'disjoint': {lf('bool_triple3')}})])
def test_get_model_triples_by_predicate_cached(test_value, expected, triple_list2):
    # testing if second invocation returns same result (testing other branch of if-condition)
    test_value.get_model_triples_by_predicate()
    # testing if triples are saved for the instance and not the class
    # if everything is correct, calling .get_model_triples_by_predicate() on another instance should not change anything
    triple_list2.get_model_triples_by_predicate()
    assert test_value.get_model_triples_by_predicate() == expected

@pytest.mark.parametrize('test_value,expected', [
    (lf('triple_list'),
        {'within': {lf('triple1'), lf('triple2')}, 'disjoint': {lf('triple3')}}),
    (lf('bool_triple_list'),
        {'within': {lf('bool_triple1'), lf('bool_triple2')}, 'disjoint': {lf('bool_triple3'), lf('bool_triple4')}, 'crosses': {lf('bool_triple5')}})])
def test_get_all_triples_by_predicate(test_value, expected):
    assert test_value.get_all_triples_by_predicate() == expected

@pytest.mark.parametrize('test_value', [(lf('triple_list')), (lf('bool_triple_list'))])
def test_get_graph_dict_keys(test_value):
    assert test_value.get_graph().keys() == {'within', 'disjoint'}

@pytest.mark.parametrize('container_type,predicate,expected', [
    (lf('triple_list'), 'within', lf('graph_within')),
    (lf('triple_list'), 'disjoint', lf('graph_disjoint')),
    (lf('bool_triple_list'), 'within', lf('graph_within')),
    (lf('bool_triple_list'), 'disjoint', lf('graph_disjoint'))
    ])
def test_get_graph_correct_graphs(container_type, predicate, expected):
    assert graphs_equal(container_type.get_graph()[predicate], expected)

@pytest.mark.parametrize('container_type,predicate,expected', [
    (lf('triple_list'), 'within', lf('graph_within')),
    (lf('triple_list'), 'disjoint', lf('graph_disjoint')),
    (lf('bool_triple_list'), 'within', lf('graph_within')),
    (lf('bool_triple_list'), 'disjoint', lf('graph_disjoint'))
    ])
def test_get_graph_correct_graphs_cached(container_type, predicate, expected, triple_list2):
    container_type.get_graph()
    # testing if graphs are saved for the instance and not the class
    # if everything is correct, calling .get_graph() on another instance should not change anything
    triple_list2.get_graph()
    assert graphs_equal(container_type.get_graph()[predicate], expected)

@pytest.mark.parametrize('test_value', [(lf('triple_list')), (lf('bool_triple_list'))])
def test_get_graph_dict_keys_entities_cached(test_value):
    # testing if method works if it is run a second time 
    test_value.get_model_entities()
    assert test_value.get_graph().keys() == {'within', 'disjoint'}

@pytest.mark.parametrize('test_value', [(lf('triple_list')), (lf('bool_triple_list'))])
def test_get_graph_dict_keys_predicates_cached(test_value):
    # testing if method works if it is run a second time 
    test_value.get_model_predicates()
    assert test_value.get_graph().keys() == {'within', 'disjoint'}

@pytest.mark.parametrize('container_type,predicate,expected', [
    (lf('triple_list'), 'within', lf('graph_within')),
    (lf('triple_list'), 'disjoint', lf('graph_disjoint')),
    (lf('bool_triple_list'), 'within', lf('graph_within')),
    (lf('bool_triple_list'), 'disjoint', lf('graph_disjoint'))
    ])
def test_get_graph_correct_graphs_entities_cached(container_type, predicate, expected):
    # testing if method works if it is run a second time 
    container_type.get_model_entities()
    assert graphs_equal(container_type.get_graph()[predicate], expected)

@pytest.mark.parametrize('container_type,predicate,expected', [
    (lf('triple_list'), 'within', lf('graph_within')),
    (lf('triple_list'), 'disjoint', lf('graph_disjoint')),
    (lf('bool_triple_list'), 'within', lf('graph_within')),
    (lf('bool_triple_list'), 'disjoint', lf('graph_disjoint'))
    ])
def test_get_graph_correct_graphs_predicates_cached(container_type, predicate, expected):
    # testing if method works if it is run a second time 
    container_type.get_model_predicates()
    assert graphs_equal(container_type.get_graph()[predicate], expected)

@pytest.mark.parametrize('test_value,expected', [(lf('triple_list'), lf('file_content_triple_list')), (lf('bool_triple_list'), lf('file_content_bool_triple_list'))])
def test_save(test_value, expected, tmp_path):
    f = tmp_path / 'test_save.json'
    test_value.save(str(f))
    with open(f,mode='r', encoding="utf-8") as loaded_file:
            loaded_model = loaded_file.read()
    assert loaded_model == expected

@pytest.mark.parametrize('test_value', [(lf('triple_list')), (lf('bool_triple_list'))])
def test_save_wrong_file(test_value, tmp_path):
    f = tmp_path / 'test_save.txt'
    with pytest.raises(ValueError):
        test_value.save(str(f))

@pytest.mark.parametrize('test_value,expected', [(lf('file_content_triple_list'), lf('triple_list')), (lf('file_content_bool_triple_list'), lf('bool_triple_list'))])
def test_load(test_value, expected, tmp_path):
    f = tmp_path / 'test_load.json'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write(test_value)
    assert expected.__class__.load(str(f)) == expected

@pytest.mark.parametrize('test_value', [(lf('triple_list')), (lf('bool_triple_list'))])
def test_load_wrong_file(test_value, tmp_path):
    f = tmp_path / 'test_load.txt'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write('some unimportant text')
    with pytest.raises(ValueError):
        test_value.__class__.load(str(f))

@pytest.mark.parametrize('test_value', [(lf('triple_list')), (lf('bool_triple_list'))])
def test_model_parametrized_name(test_value):
    # ensures class title can be handled by the used APIs
    assert fullmatch('^[a-zA-Z0-9_-]+$', test_value.model_parametrized_name(tuple())) is not None