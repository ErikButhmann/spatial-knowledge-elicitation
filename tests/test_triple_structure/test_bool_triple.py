import pytest
from pytest_lazy_fixtures import lf

from src.triple_structure.triple import Triple
from src.triple_structure.triple import BoolTriple


# fixtures
@pytest.fixture
def triple() -> Triple:
    return Triple(subject='Dresden', predicate='within', object='Saxony')

@pytest.fixture
def true_triple(triple) -> BoolTriple:
    return BoolTriple(triple=triple, truthful=True)

@pytest.fixture
def false_triple(triple) -> BoolTriple:
    return BoolTriple(triple=triple, truthful=False)


# tests
@pytest.mark.parametrize("test_value", [(lf('true_triple')), (lf('false_triple'))])
def test_get_basic_triple(test_value, triple):
    assert test_value.get_basic_triple() == triple

@pytest.mark.parametrize("test_value,expected", [(lf('true_triple'), True), (lf('false_triple'), False)])
def test_part_of_model(test_value, expected):
    assert test_value.part_of_model() == expected

@pytest.mark.parametrize("test_value", [(lf('true_triple')), (lf('false_triple'))])
def test_get_subject(test_value):
    assert test_value.get_subject() == 'Dresden'

@pytest.mark.parametrize("test_value", [(lf('true_triple')), (lf('false_triple'))])
def test_get_predicate(test_value):
    assert test_value.get_predicate() == 'within'

@pytest.mark.parametrize("test_value", [(lf('true_triple')), (lf('false_triple'))])
def test_get_object(test_value):
    assert test_value.get_object() == 'Saxony'
