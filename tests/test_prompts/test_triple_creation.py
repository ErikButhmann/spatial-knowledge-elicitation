import pytest
from pytest_lazy_fixtures import lf

from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList
from src.prompts.triple_creation_prompt import TripleCreationPrompt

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
def ground_truth(triple1, triple2, triple3) -> TripleList[Triple]:
    return TripleList[Triple](triples=[triple1, triple2, triple3])


# tests
@pytest.mark.parametrize('input,expected', [('Germany', 1), ('Dresden', 1), ('Berlin', 1), ('within', 1),('disjoint', 1), (',', 3), ('Entities:', 1), ('Relationships:', 1)])
def test_get_user_content_count(ground_truth, input, expected):
    prompt = TripleCreationPrompt(ground_truth)
    assert prompt.get_user_content().count(input) == expected

def test_get_user_content_start(ground_truth):
    prompt = TripleCreationPrompt(ground_truth)
    assert prompt.get_user_content().startswith('Entities:')
