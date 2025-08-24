import pytest
from pytest_lazy_fixtures import lf

from typing import override

from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList
from src.prompts.prompt_templates import PROMPT_TEMPLATES

from src.prompts.base_prompt import BasePrompt
from src.prompts.triple_creation_prompt import TripleCreationPrompt
from src.prompts.bool_prompt import BoolPrompt
from src.prompts.cloze_prompt import ClozePrompt


##### fixtures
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
    return Triple(subject='Elbe', predicate='crosses', object='Dresden')

@pytest.fixture
def triple5() -> Triple:
    return Triple(subject='Germany', predicate='contains', object='Dresden')

@pytest.fixture
def ground_truth1(triple1, triple2, triple3) -> TripleList[Triple]:
    '''basic ground truth with 3 triples, 3 entities, 2 relations
    '''
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def ground_truth2(triple1, triple2, triple3, triple4) -> TripleList[Triple]:
    '''basic ground truth with 4 triples, 4 entities, 3 relations
    '''
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def ground_truth3(triple1, triple2, triple3, triple5) -> TripleList[Triple]:
    '''basic ground truth with 4 triples, 3 entities, 3 relations
    '''
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple5])


##### tests
### Base Prompt
class ConcreteBasePrompt1(BasePrompt):
    '''Concrete Subclass of BasePrompt. Needed to test correct combination of system and user prompt.
    Implementations of abstract methods of BasePrompt are not meaningful and only for testing purposes.
    '''

    @override
    def get_sys_content(self) -> str:
        return 'this is the system prompt'

    @override
    def get_user_content(self) -> str:
        return 'this is the user prompt'

class ConcreteBasePrompt2(BasePrompt):
    '''Concrete Subclass of BasePrompt. Needed to test correct combination of system and user prompt.
    Implementations of abstract methods of BasePrompt are not meaningful and only for testing purposes.
    '''

    @override
    def get_sys_content(self) -> str:
        return 'this is another system prompt'

    @override
    def get_user_content(self) -> str:
        return 'this is another user prompt'


@pytest.mark.parametrize('ground_truth,concrete_base_prompt,expected', [(lf('ground_truth1'), ConcreteBasePrompt1,
                                                                         [{"role": "system", "content":"this is the system prompt"}, {"role": "user", "content":"this is the user prompt"}]),
                                                                         (lf('ground_truth2'), ConcreteBasePrompt1,
                                                                         [{"role": "system", "content":"this is the system prompt"}, {"role": "user", "content":"this is the user prompt"}]),
                                                                         (lf('ground_truth3'), ConcreteBasePrompt1,
                                                                         [{"role": "system", "content":"this is the system prompt"}, {"role": "user", "content":"this is the user prompt"}]),
                                                                         (lf('ground_truth1'), ConcreteBasePrompt2,
                                                                         [{"role": "system", "content":"this is another system prompt"}, {"role": "user", "content":"this is another user prompt"}]),
                                                                         (lf('ground_truth2'), ConcreteBasePrompt2,
                                                                         [{"role": "system", "content":"this is another system prompt"}, {"role": "user", "content":"this is another user prompt"}]),
                                                                         (lf('ground_truth3'), ConcreteBasePrompt2,
                                                                         [{"role": "system", "content":"this is another system prompt"}, {"role": "user", "content":"this is another user prompt"}])])
def test_get_prompt_message(ground_truth, concrete_base_prompt, expected):
    my_base_prompt = concrete_base_prompt(ground_truth=ground_truth)
    assert my_base_prompt.get_prompt_message() == expected

@pytest.mark.parametrize('ground_truth,concrete_base_prompt,expected', [(lf('ground_truth1'), ConcreteBasePrompt1,
                                                                         [{"role": "system", "content":"this is the system prompt"}, {"role": "user", "content":"this is the user prompt"}]),
                                                                         (lf('ground_truth2'), ConcreteBasePrompt1,
                                                                         [{"role": "system", "content":"this is the system prompt"}, {"role": "user", "content":"this is the user prompt"}]),
                                                                         (lf('ground_truth3'), ConcreteBasePrompt1,
                                                                         [{"role": "system", "content":"this is the system prompt"}, {"role": "user", "content":"this is the user prompt"}]),
                                                                         (lf('ground_truth1'), ConcreteBasePrompt2,
                                                                         [{"role": "system", "content":"this is another system prompt"}, {"role": "user", "content":"this is another user prompt"}]),
                                                                         (lf('ground_truth2'), ConcreteBasePrompt2,
                                                                         [{"role": "system", "content":"this is another system prompt"}, {"role": "user", "content":"this is another user prompt"}]),
                                                                         (lf('ground_truth3'), ConcreteBasePrompt2,
                                                                         [{"role": "system", "content":"this is another system prompt"}, {"role": "user", "content":"this is another user prompt"}])])
def test_get_prompt_message_cached(ground_truth, concrete_base_prompt, expected):
    '''tests if saving of prompt message in prompt object works correctly. A prompt object should produce the same prompt message all the time.
    '''
    my_base_prompt = concrete_base_prompt(ground_truth=ground_truth)
    first_message = my_base_prompt.get_prompt_message()
    assert first_message == my_base_prompt.get_prompt_message()
    assert my_base_prompt.get_prompt_message() == expected


### TripleCreationPrompt
# expected results
# these result fixtures match the ground truth fixtures above
@pytest.fixture
def tpc_expected_user1() -> str:
    '''expected result of user prompt for ground truth 1
    '''
    return 'Entities: Berlin, Dresden, Germany. Relationships: disjoint, within.'

@pytest.fixture
def tpc_expected_user2() -> str:
    '''expected result of user prompt for ground truth 2
    '''
    return 'Entities: Berlin, Dresden, Elbe, Germany. Relationships: crosses, disjoint, within.'

@pytest.fixture
def tpc_expected_user3() -> str:
    '''expected result of user prompt for ground truth 3
    '''
    return 'Entities: Berlin, Dresden, Germany. Relationships: contains, disjoint, within.'

# tests
@pytest.mark.parametrize('ground_truth,expected', [(lf('ground_truth1'), lf('tpc_expected_user1')),
                                                   (lf('ground_truth2'), lf('tpc_expected_user2')),
                                                   (lf('ground_truth3'), lf('tpc_expected_user3'))])
def test_tpc_get_user_content(ground_truth, expected):
    my_prompt = TripleCreationPrompt(ground_truth)
    assert my_prompt.get_user_content() == expected

@pytest.mark.parametrize('ground_truth', [(lf('ground_truth1')),
                                          (lf('ground_truth2')),
                                          (lf('ground_truth3'))])
def test_tpc_get_sys_content(ground_truth):
    my_prompt = TripleCreationPrompt(ground_truth)
    assert my_prompt.get_sys_content() == PROMPT_TEMPLATES['triple_creation']['sys']


### ClozePrompt
# expected results
# these result fixtures match the ground truth fixtures above
@pytest.fixture
def cloze_expected_user1() -> str:
    '''expected result of user prompt for ground truth 1
    '''
    return 'Relationships: disjoint, within. Triples: (Berlin, ? ,Germany);(Dresden, ? ,Berlin);(Dresden, ? ,Germany)'

@pytest.fixture
def cloze_expected_user2() -> str:
    '''expected result of user prompt for ground truth 2
    '''
    return 'Relationships: crosses, disjoint, within. Triples: (Berlin, ? ,Germany);(Dresden, ? ,Berlin);(Dresden, ? ,Germany);(Elbe, ? ,Dresden)'

@pytest.fixture
def cloze_expected_user3() -> str:
    '''expected result of user prompt for ground truth 3
    '''
    return 'Relationships: contains, disjoint, within. Triples: (Berlin, ? ,Germany);(Dresden, ? ,Berlin);(Dresden, ? ,Germany);(Germany, ? ,Dresden)'

#tests
@pytest.mark.parametrize('ground_truth,expected', [(lf('ground_truth1'), lf('cloze_expected_user1')),
                                                   (lf('ground_truth2'), lf('cloze_expected_user2')),
                                                   (lf('ground_truth3'), lf('cloze_expected_user3'))])
def test_cloze_get_user_content(ground_truth, expected):
    my_prompt = ClozePrompt(ground_truth)
    assert my_prompt.get_user_content() == expected

@pytest.mark.parametrize('ground_truth', [(lf('ground_truth1')),
                                          (lf('ground_truth2')),
                                          (lf('ground_truth3'))])
def test_cloze_get_sys_content(ground_truth):
    my_prompt = ClozePrompt(ground_truth)
    assert my_prompt.get_sys_content() == PROMPT_TEMPLATES['cloze']['sys']


### BoolPrompt
# expected results
# these result fixtures match the ground truth fixtures above
@pytest.fixture
def bool_expected_user1() -> str:
    '''expected result of user prompt for ground truth 1
    '''
    return '(Berlin, disjoint, Berlin);(Berlin, disjoint, Dresden);(Berlin, disjoint, Germany);(Berlin, within, Berlin);(Berlin, within, Dresden);(Berlin, within, Germany);(Dresden, disjoint, Berlin);(Dresden, disjoint, Dresden);(Dresden, disjoint, Germany);(Dresden, within, Berlin);(Dresden, within, Dresden);(Dresden, within, Germany);(Germany, disjoint, Berlin);(Germany, disjoint, Dresden);(Germany, disjoint, Germany);(Germany, within, Berlin);(Germany, within, Dresden);(Germany, within, Germany)'

@pytest.fixture
def bool_expected_user2() -> str:
    '''expected result of user prompt for ground truth 2
    '''
    return '(Berlin, crosses, Berlin);(Berlin, crosses, Dresden);(Berlin, crosses, Elbe);(Berlin, crosses, Germany);(Berlin, disjoint, Berlin);(Berlin, disjoint, Dresden);(Berlin, disjoint, Elbe);(Berlin, disjoint, Germany);(Berlin, within, Berlin);(Berlin, within, Dresden);(Berlin, within, Elbe);(Berlin, within, Germany);(Dresden, crosses, Berlin);(Dresden, crosses, Dresden);(Dresden, crosses, Elbe);(Dresden, crosses, Germany);(Dresden, disjoint, Berlin);(Dresden, disjoint, Dresden);(Dresden, disjoint, Elbe);(Dresden, disjoint, Germany);(Dresden, within, Berlin);(Dresden, within, Dresden);(Dresden, within, Elbe);(Dresden, within, Germany);(Elbe, crosses, Berlin);(Elbe, crosses, Dresden);(Elbe, crosses, Elbe);(Elbe, crosses, Germany);(Elbe, disjoint, Berlin);(Elbe, disjoint, Dresden);(Elbe, disjoint, Elbe);(Elbe, disjoint, Germany);(Elbe, within, Berlin);(Elbe, within, Dresden);(Elbe, within, Elbe);(Elbe, within, Germany);(Germany, crosses, Berlin);(Germany, crosses, Dresden);(Germany, crosses, Elbe);(Germany, crosses, Germany);(Germany, disjoint, Berlin);(Germany, disjoint, Dresden);(Germany, disjoint, Elbe);(Germany, disjoint, Germany);(Germany, within, Berlin);(Germany, within, Dresden);(Germany, within, Elbe);(Germany, within, Germany)'

@pytest.fixture
def bool_expected_user3() -> str:
    '''expected result of user prompt for ground truth 3
    '''
    return '(Berlin, contains, Berlin);(Berlin, contains, Dresden);(Berlin, contains, Germany);(Berlin, disjoint, Berlin);(Berlin, disjoint, Dresden);(Berlin, disjoint, Germany);(Berlin, within, Berlin);(Berlin, within, Dresden);(Berlin, within, Germany);(Dresden, contains, Berlin);(Dresden, contains, Dresden);(Dresden, contains, Germany);(Dresden, disjoint, Berlin);(Dresden, disjoint, Dresden);(Dresden, disjoint, Germany);(Dresden, within, Berlin);(Dresden, within, Dresden);(Dresden, within, Germany);(Germany, contains, Berlin);(Germany, contains, Dresden);(Germany, contains, Germany);(Germany, disjoint, Berlin);(Germany, disjoint, Dresden);(Germany, disjoint, Germany);(Germany, within, Berlin);(Germany, within, Dresden);(Germany, within, Germany)'

#tests
@pytest.mark.parametrize('ground_truth,expected', [(lf('ground_truth1'), lf('bool_expected_user1')),
                                                   (lf('ground_truth2'), lf('bool_expected_user2')),
                                                   (lf('ground_truth3'), lf('bool_expected_user3'))])
def test_bool_get_user_content(ground_truth, expected):
    my_prompt = BoolPrompt(ground_truth)
    assert my_prompt.get_user_content() == expected

@pytest.mark.parametrize('ground_truth', [(lf('ground_truth1')),
                                          (lf('ground_truth2')),
                                          (lf('ground_truth3'))])
def test_bool_get_sys_content(ground_truth):
    my_prompt = BoolPrompt(ground_truth)
    assert my_prompt.get_sys_content() == PROMPT_TEMPLATES['bool']['sys']
