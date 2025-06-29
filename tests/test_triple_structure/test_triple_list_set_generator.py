import pytest

from src.triple_structure.triple_container_generator import TripleListSetGenerator
from src.triple_structure.triple import Triple

# fixtures
@pytest.fixture
def triple_set() -> set[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Elbe', predicate='crosses', object='Dresden')
    triple5 = Triple(subject='Elbe', predicate='crosses', object='Germany')
    triple6 = Triple(subject='Germany', predicate='contains', object='Berlin')
    triple7 = Triple(subject='Germany', predicate='contains', object='Dresden')
    triple8 = Triple(subject='Berlin', predicate='touches', object='Brandenburg')
    triple9 = Triple(subject='Brandenburg', predicate='touches', object='Berlin')
    # without type: ignore the following line provoces a type error since pydantic models are not hashable by default
    # however our models are hashable sinde they have frozen fields and are frozen themselve
    triple_set = {triple1, triple2, triple3, triple4, triple5, triple6, triple7, triple8, triple9} # type: ignore
    return triple_set

#tests
def test_create_triple_container(triple_set):
    generator = TripleListSetGenerator()
    triple_list = generator.create_triple_container(entities=triple_set, relationships=[])
    assert triple_list.get_all_triples() == triple_set