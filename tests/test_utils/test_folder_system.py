import pytest

from src.utils.folder_system import create_folder_system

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

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 3),
                                                   (['prompt1'], ['llm1'], 3),
                                                   (['prompt1', 'prompt2'], ['llm1'], 3),
                                                   (['prompt1'], ['llm1', 'llm2'], 3)])
def test_create_folder_system_sub_folders_eval(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 2),
                                                   (['prompt1'], ['llm1', 'llm2'], 1)])
def test_create_folder_system_sub_folders_rq1(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'rq1'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 1),
                                                   (['prompt1'], ['llm1', 'llm2'], 2)])
def test_create_folder_system_sub_sub_folders_rq1(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'rq1' / 'prompt1'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 1),
                                                   (['prompt1'], ['llm1', 'llm2'], 2)])
def test_create_folder_system_sub_folders_rq2(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'rq2'
    assert len(list(root.iterdir())) == expected

@pytest.mark.parametrize('prompts,llms,expected', [(['prompt1', 'prompt2'], ['llm1', 'llm2'], 2),
                                                   (['prompt1'], ['llm1'], 1),
                                                   (['prompt1', 'prompt2'], ['llm1'], 2),
                                                   (['prompt1'], ['llm1', 'llm2'], 1)])
def test_create_folder_system_sub_folders_rq3(tmp_path, prompts, llms, expected):
    root = str(tmp_path)
    create_folder_system(root=root, prompts=prompts, llms=llms)
    root = tmp_path / 'evaluation' / 'rq3'
    assert len(list(root.iterdir())) == expected