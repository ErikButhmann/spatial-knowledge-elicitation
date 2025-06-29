import pytest

from src.triple_structure.triple_container_generator import TripleListDummyGenerator
from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList

# fixtures
@pytest.fixture
def triple_list() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Elbe', predicate='crosses', object='Dresden')
    triple5 = Triple(subject='Elbe', predicate='crosses', object='Germany')
    triple6 = Triple(subject='Germany', predicate='contains', object='Berlin')
    triple7 = Triple(subject='Germany', predicate='contains', object='Dresden')
    triple8 = Triple(subject='Berlin', predicate='touches', object='Brandenburg')
    triple9 = Triple(subject='Brandenburg', predicate='touches', object='Berlin')
    triple_list = TripleList(triples = [triple1, triple2, triple3, triple4, triple5, triple6, triple7, triple8, triple9])
    return triple_list

#tests
def test_create_triple_container_exactly(triple_list):
    generator = TripleListDummyGenerator()
    assert generator.create_triple_container(entities=[], relationships=[]) == triple_list

def test_create_triple_container_sets(triple_list):
    generator = TripleListDummyGenerator()
    new_triple_list = generator.create_triple_container(entities=[], relationships=[])
    assert new_triple_list.get_all_entities() == triple_list.get_all_entities()