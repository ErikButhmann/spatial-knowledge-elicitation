import pytest
from pytest_lazy_fixtures import lf

from pathlib import Path
from pydantic import ValidationError

from src.serialization.result_serialization import ModelSource, TripleListSerialization
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_list import TripleList
from src.utils.folder_system import create_folder_system, load_serialization_list, get_llm_and_prompt_names


####### create_folder_system ##############################

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 3),
                                                   (['prompt1'], ['llm1'], 3),
                                                   (['prompt1', 'prompt2'], ['llm1'], 3),
                                                   (['prompt1'], ['llm1', 'llm2'], 3)])
def test_create_folder_system_super_folders(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    assert len(list(tmp_path.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms', [([], []),
                                        ([], ['llm1', 'llm2']),
                                        (['prompt1', 'prompt2'], [])])
def test_create_folder_system_exceptions(tmp_path, prompts, llms):
    root = str(tmp_path)
    with pytest.raises(ValueError):
        create_folder_system(root=root, prompts=prompts, llms=llms)

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 2),
                                                   (['prompt1'], ['llm1', 'llm2'], 1)])
def test_create_folder_system_sub_folders_elic(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'elicitation'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 1),
                                                   (['prompt1'], ['llm1', 'llm2'], 2)])
def test_create_folder_system_sub_sub_folders_elic(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'elicitation' / 'prompt1'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 4),
                                                   (['prompt1'], ['llm1'], 4),
                                                   (['prompt1', 'prompt2'], ['llm1'], 4),
                                                   (['prompt1'], ['llm1', 'llm2'], 4)])
def test_create_folder_system_sub_folders_eval(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 2),
                                                   (['prompt1'], ['llm1', 'llm2'], 1)])
def test_create_folder_system_sub_folders_bin_class(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'bin_class'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 1),
                                                   (['prompt1'], ['llm1', 'llm2'], 2)])
def test_create_folder_system_sub_sub_folders_bin_class(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'bin_class' / 'prompt1'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 1),
                                                   (['prompt1'], ['llm1', 'llm2'], 2)])
def test_create_folder_system_sub_folders_graph_comp_prompt(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'graph_comp_promptVprompt'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 2),
                                                   (['prompt1'], ['llm1', 'llm2'], 1)])
def test_create_folder_system_sub_folders_graph_comp_llm(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'graph_comp_llmVllm'
    assert len(list(root.iterdir())) == expected

##############################################################


####### load_serialization_list ##############################

# fixtures
@pytest.fixture
def triples1() -> list[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    return [triple1, triple2]

@pytest.fixture
def triples2() -> list[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Saxony')
    triple2 = Triple(subject='Berlin', predicate='disjoint', object='Dresden')
    return [triple1, triple2]

@pytest.fixture
def model_source1() -> ModelSource:
    return ModelSource(source_name='llm1', prompt_type='BoolPrompt')

@pytest.fixture
def model_source2() -> ModelSource:
    return ModelSource(source_name='llm2', prompt_type='BoolPrompt')

@pytest.fixture
def bool_serialization_list1(triples1, triples2, model_source1, model_source2) -> list[TripleListSerialization[BoolTriple]]:
    bool_triple1 = BoolTriple(triple=triples1[0], truthful=True)
    bool_triple2 = BoolTriple(triple=triples1[1], truthful=False)
    bool_triple3 = BoolTriple(triple=triples2[0], truthful=True)
    bool_triple4 = BoolTriple(triple=triples2[1], truthful=False)
    triple_list1 = TripleList[BoolTriple](triples=[bool_triple1, bool_triple2])
    triple_list2 = TripleList[BoolTriple](triples=[bool_triple3, bool_triple4])
    seria1 = TripleListSerialization[BoolTriple](model_source=model_source1, model_triples=triple_list1)
    seria2 = TripleListSerialization[BoolTriple](model_source=model_source2, model_triples=triple_list2)
    return [seria1, seria2]

@pytest.fixture
def bool_serialization_list2(triples1, model_source1) -> list[TripleListSerialization[BoolTriple]]:
    bool_triple1 = BoolTriple(triple=triples1[0], truthful=True)
    bool_triple2 = BoolTriple(triple=triples1[1], truthful=False)
    triple_list1 = TripleList[BoolTriple](triples=[bool_triple1, bool_triple2])
    seria1 = TripleListSerialization[BoolTriple](model_source=model_source1, model_triples=triple_list1)
    return [seria1]

@pytest.fixture
def serialization_list1(triples1, triples2, model_source1, model_source2) -> list[TripleListSerialization[Triple]]:
    triple_list1 = TripleList[Triple](triples=triples1)
    triple_list2 = TripleList[Triple](triples=triples2)
    seria1 = TripleListSerialization[Triple](model_source=model_source1, model_triples=triple_list1)
    seria2 = TripleListSerialization[Triple](model_source=model_source2, model_triples=triple_list2)
    return [seria1, seria2]

@pytest.fixture
def serialization_list2(triples1, model_source1) -> list[TripleListSerialization[Triple]]:
    triple_list1 = TripleList[Triple](triples=triples1)
    seria1 = TripleListSerialization[Triple](model_source=model_source1, model_triples=triple_list1)
    return [seria1]


# tests

@pytest.mark.xfail
@pytest.mark.parametrize('input', [(lf('bool_serialization_list1')),
                                   (lf('bool_serialization_list2'))])
def test_load_bool_seria(tmp_path, input):
    '''tests whether BoolTriple lists are loaded in folders named after BoolPrompt
    this is a legacy since BoolPrompt generate normal triples now.
    The load_serialization_list function does not distinguish between BoolTriple or
    Triple anymore. Therefore we expect this test to fail (xfail).
    '''
    save_dir = tmp_path / 'BoolPrompt'
    save_dir.mkdir()
    for i in range(len(input)):
        save_str = str(save_dir / ('temp_save' + str(i) + '.json'))
        input[i].save(save_str)
    assert load_serialization_list(save_dir) == input

@pytest.mark.parametrize('input', [(lf('serialization_list1')),
                                   (lf('serialization_list2'))])
def test_load_seria(tmp_path, input):
    save_dir = tmp_path / 'TripleCreationPrompt'
    save_dir.mkdir()
    for i in range(len(input)):
        save_str = str(save_dir / ('temp_save' + str(i) + '.json'))
        input[i].save(save_str)
    assert load_serialization_list(save_dir) == input

@pytest.mark.xfail
@pytest.mark.parametrize('input', [(lf('serialization_list1')),
                                   (lf('serialization_list2'))])
def test_load_wrong_triple_type1(tmp_path, input):
    '''tests whether an exception is thrown if we try to load TripleLists
    with normal Triples from a BoolPrompt-Folder.
    this is a legacy test since the BoolPrompt does not return BoolTriples
    anymore. Therefore we expect this test to fail (xfail).
    '''
    save_dir = tmp_path / 'BoolPrompt'
    save_dir.mkdir()
    for i in range(len(input)):
        save_str = str(save_dir / ('temp_save' + str(i) + '.json'))
        input[i].save(save_str)
    with pytest.raises(ValidationError):
        load_serialization_list(save_dir)

@pytest.mark.parametrize('input', [(lf('bool_serialization_list1')),
                                   (lf('bool_serialization_list2'))])
def test_load_wrong_triple_type2(tmp_path, input):
    save_dir = tmp_path / 'TripleCreationPrompt'
    save_dir.mkdir()
    for i in range(len(input)):
        save_str = str(save_dir / ('temp_save' + str(i) + '.json'))
        input[i].save(save_str)
    with pytest.raises(ValidationError):
        load_serialization_list(save_dir)

def test_empty_folder(tmp_path):
    assert load_serialization_list(tmp_path) == []

##############################################################


####### get_llm_and_prompt_names ##############################


# fixtures
@pytest.fixture
def expected_folder_structure1() -> tuple[set[str], set[str]]:
    return ({'prompt1', 'prompt2', 'prompt3'}, {'llm1', 'llm2', 'llm3'})

@pytest.fixture
def folder_structure1(tmp_path, expected_folder_structure1) -> Path:
    for prompt_name in expected_folder_structure1[0]:
        prompt_path = tmp_path / prompt_name
        prompt_path.mkdir()
        for llm_name in expected_folder_structure1[1]:
            llm_path = prompt_path / llm_name
            llm_path.mkdir()
    return tmp_path

@pytest.fixture
def expected_folder_structure2() -> tuple[set[str], set[str]]:
    return ({'my_prompt1', 'my_prompt2'}, {'my_llm1', 'my_llm2', 'my_llm3'})

@pytest.fixture
def folder_structure2(tmp_path, expected_folder_structure2) -> Path:
    for prompt_name in expected_folder_structure2[0]:
        prompt_path = tmp_path / prompt_name
        prompt_path.mkdir()
        for llm_name in expected_folder_structure2[1]:
            llm_path = prompt_path / llm_name
            llm_path.mkdir()
    return tmp_path

@pytest.fixture
def folder_structure3(tmp_path, expected_folder_structure1) -> Path:
    for prompt_name in expected_folder_structure1[0]:
        prompt_path = tmp_path / prompt_name
        prompt_path.mkdir()
        for llm_name in expected_folder_structure1[1]:
            llm_path = prompt_path / llm_name
            llm_path.mkdir()
            #create additional file
            new_file = prompt_path / (llm_name + '.txt')
            with open(new_file, 'w') as x:
                pass
    return tmp_path

@pytest.fixture
def expected_folder_structure4() -> tuple[set[str], set[str]]:
    return ({'my_prompt1', 'my_prompt2',}, set())

@pytest.fixture
def folder_structure4(tmp_path, expected_folder_structure4) -> Path:
    for prompt_name in expected_folder_structure4[0]:
        prompt_path = tmp_path / prompt_name
        prompt_path.mkdir()
        for llm_name in expected_folder_structure4[1]:
            llm_path = prompt_path / llm_name
            llm_path.mkdir()
    return tmp_path

@pytest.fixture
def expected_folder_structure5() -> tuple[set[str], set[str]]:
    return (set(), set())

@pytest.fixture
def folder_structure5(tmp_path, expected_folder_structure5) -> Path:
    for prompt_name in set(): # type:ignore
        prompt_path = tmp_path / prompt_name
        prompt_path.mkdir()
        for llm_name in {'my_llm1', 'my_llm2', 'my_llm3'}:
            llm_path = prompt_path / llm_name
            llm_path.mkdir()
    return tmp_path


# tests
@pytest.mark.parametrize('folder,expected', [(lf('folder_structure1'), lf('expected_folder_structure1')),
                                             (lf('folder_structure2'), lf('expected_folder_structure2')),
                                              (lf('folder_structure3'), lf('expected_folder_structure1')),
                                              (lf('folder_structure4'), lf('expected_folder_structure4')),
                                              (lf('folder_structure5'), lf('expected_folder_structure5'))])
def test_get_llm_and_prompt_names_correct_names(folder, expected):
    prompt_names, llm_names = get_llm_and_prompt_names(folder)
    assert set(prompt_names) == expected[0]
    assert set(llm_names) == expected[1]

@pytest.mark.parametrize('folder,expected', [(lf('folder_structure1'), lf('expected_folder_structure1')),
                                             (lf('folder_structure2'), lf('expected_folder_structure2')),
                                              (lf('folder_structure3'), lf('expected_folder_structure1')),
                                              (lf('folder_structure4'), lf('expected_folder_structure4')),
                                              (lf('folder_structure5'), lf('expected_folder_structure5'))])
def test_get_llm_and_prompt_names_correct_order(folder, expected):
    prompt_names, llm_names = get_llm_and_prompt_names(folder)
    assert prompt_names == sorted(expected[0])
    assert llm_names == sorted(expected[1])
