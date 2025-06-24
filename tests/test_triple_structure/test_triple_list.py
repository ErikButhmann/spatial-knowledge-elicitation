import pytest
from pytest_lazy_fixtures import lf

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
def bool_triple_list(bool_triple1, bool_triple2, bool_triple3, bool_triple4, bool_triple5) -> TripleList[BoolTriple]:
    return TripleList[BoolTriple](triples=[bool_triple1, bool_triple2, bool_triple3, bool_triple4, bool_triple5])


# tests
@pytest.mark.parametrize("test_value,expected", [(lf('triple_list'), {'Dresden', 'Germany', 'Berlin'}), (lf('bool_triple_list'), {'Dresden', 'Germany', 'Berlin'})])
def test_get_model_entities(test_value, expected):
    assert test_value.get_model_entities() == expected

@pytest.mark.parametrize("test_value,expected", [(lf('triple_list'), {'Dresden', 'Germany', 'Berlin'}), (lf('bool_triple_list'), {'Dresden', 'Germany', 'Berlin'})])
def test_get_model_entities_cached(test_value, expected):
    # testing if second invocation returns same result (testing other branch of if-condition)
    test_value.get_model_entities()
    assert test_value.get_model_entities() == expected

@pytest.mark.parametrize("test_value,expected", [(lf('triple_list'), {'Dresden', 'Germany', 'Berlin'}), (lf('bool_triple_list'), {'Dresden', 'Germany', 'Berlin', 'Saxony'})])
def test_get_all_entities(test_value, expected):
    assert test_value.get_all_entities() == expected

@pytest.mark.parametrize("test_value,expected", [(lf('triple_list'), {'within', 'disjoint'}), (lf('bool_triple_list'), {'within', 'disjoint'})])
def test_get_model_predicates(test_value, expected):
    assert test_value.get_model_predicates() == expected

@pytest.mark.parametrize("test_value,expected", [(lf('triple_list'), {'within', 'disjoint'}), (lf('bool_triple_list'), {'within', 'disjoint'})])
def test_get_model_predicates_cached(test_value, expected):
    # testing if second invocation returns same result (testing other branch of if-condition)
    test_value.get_model_predicates()
    assert test_value.get_model_predicates() == expected

@pytest.mark.parametrize("test_value,expected", [(lf('triple_list'), {'within', 'disjoint'}), (lf('bool_triple_list'), {'within', 'disjoint', 'crosses'})])
def test_get_all_predicates(test_value, expected):
    assert test_value.get_all_predicates() == expected

@pytest.mark.parametrize("test_value,expected",
        [(lf('triple_list'), {lf('triple1'), lf('triple2'), lf('triple3')}),
          (lf('bool_triple_list'), {lf('bool_triple1'), lf('bool_triple2'), lf('bool_triple3')})])
def test_get_model_triples(test_value, expected):
    assert test_value.get_model_triples() == expected

@pytest.mark.parametrize("test_value,expected", [
    (lf('triple_list'),
        {lf('triple1'), lf('triple2'), lf('triple3')}),
    (lf('bool_triple_list'),
        {lf('bool_triple1'), lf('bool_triple2'), lf('bool_triple3'), lf('bool_triple4'), lf('bool_triple5')})])
def test_get_all_triples(test_value, expected):
    assert test_value.get_all_triples() == expected
