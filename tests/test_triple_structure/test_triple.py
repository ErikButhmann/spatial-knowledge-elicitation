import pytest

from src.triple_structure.triple import Triple


# fixtures
@pytest.fixture
def triple() -> Triple:
    return Triple(subject='Dresden', predicate='within', object='Saxony')


# tests
def test_get_basic_triple(triple):
    assert triple.get_basic_triple() == triple

def test_part_of_model(triple):
    assert triple.part_of_model() == True
