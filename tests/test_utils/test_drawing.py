import pytest

from src.utils.drawing import draw_spatial_relationship_model
from src.triple_structure.triple import Triple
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
def triple_list(triple1, triple2, triple3) -> TripleList[Triple]:
    return TripleList[Triple](triples=[triple1, triple2, triple3])


# tests
def test_draw_spatial_relationship_model_wrong_relationship(triple_list):
    with pytest.raises(ValueError):
        draw_spatial_relationship_model(triple_list, relationships='contains')
