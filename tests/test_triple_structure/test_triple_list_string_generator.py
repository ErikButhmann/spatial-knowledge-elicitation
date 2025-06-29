import pytest
from collections.abc import Callable

from src.triple_structure.triple_container_generator import TripleListStringGenerator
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

@pytest.fixture
def within_fun() -> Callable:
    def within(subject: str, object:str) -> bool:
        if (subject == 'Dresden' or subject=='Berlin') and object=='Germany':
            return True
        else:
            return False
    return within

@pytest.fixture
def disjoint_fun() -> Callable:
    def disjoint(subject: str, object:str) -> bool:
        if subject == 'Dresden' and object=='Berlin':
            return True
        else:
            return False
    return disjoint

# tests
def test_create_triple_container(within_fun, disjoint_fun, triple_list):
    generator = TripleListStringGenerator()
    new_triple_list = generator.create_triple_container(entities=['Berlin', 'Dresden', 'Germany'], relationships=[within_fun, disjoint_fun])
    assert new_triple_list.get_all_triples() == triple_list.get_all_triples()
