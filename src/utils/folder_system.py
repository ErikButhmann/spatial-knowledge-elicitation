from collections.abc import Iterable
from pathlib import Path

from src.serialization.result_serialization import TripleListSerialization
from src.triple_structure.interfaces import AbstractTriple
from src.triple_structure.triple import Triple

def create_folder_system(root: str, prompts: Iterable[str], llms: Iterable[str]) -> None:
    '''Creates a folder system for storing elicitation and evaluation results. The folder system
    will have the following structure:
    |-root
        |-ground_truth
        |-elicitation
            |-prompt1
                |-llm1
                |-llm2
                ...
            |-prompt2
                ...
            ...
        |-evaluation
            |-bin_class
                |-prompt1
                    |-llm1
                    |-llm2
                    ...
                |-prompt2
                    ...
                ...
            |-graph_comp_promptVprompt
                |-llm1
                |-llm2
                ...
            |-graph_comp_llmVllm
                |-prompt1
                |-prompt2
                ...
            |-consistency
                |-prompt1
                    |-llm1
                    |-llm2
                    ...
                |-prompt2
                    ...
                ...
    This function is tightly coupled to the special research interests of this thesis because it uses
    a strictly defined folder structure.

    Args:
        root (str):                 string representation of the root path. Can be an existing
                                    folder or not. If it does not exist, it will be created.
        prompts (Iterable[str]):    iterable of strings representing the prompts to use in the
                                    elicitation. These prompt names will be used for some folder
                                    names.
        llms (Iterable[str]):       iterable of strings representing the llms to prompt in the
                                    elicitation. These llms names will be used for some folder
                                    names.
    '''
    if len(list(prompts)) == 0 or len(list(llms)) == 0:
        raise ValueError('No prompt types or llms specified for folder creation. Cannot create meaningful folder system.')
    r = Path(root)
    end_folders = []
    end_folders.extend([r / 'elicitation' / prompt / llm for llm in llms for prompt in prompts])
    end_folders.extend([r / 'evaluation' / 'bin_class' / prompt / llm for llm in llms for prompt in prompts])
    end_folders.extend([r / 'evaluation' / 'graph_comp_promptVprompt' / llm for llm in llms])
    end_folders.extend([r / 'evaluation' / 'graph_comp_llmVllm' / prompt for prompt in prompts])
    end_folders.extend([r / 'evaluation' / 'consistency' / prompt / llm for llm in llms for prompt in prompts])
    end_folders.append(r / 'ground_truth')
    for f in end_folders:
        f.mkdir(parents=True)


def load_serialization_list(load_folder: Path) -> list[TripleListSerialization[AbstractTriple]]:
    '''Loads all TripleListSerialization-Objects which are stored as jsons in the given folder and
    returns them in a list.
    This function is tightly coupled to the special research interests of this thesis because it uses
    a strictly defined folder structure and assumes some prompting-techniques.

    Args:
        load_folder (pathlib.Path): the path to the folder which contains the TripleListSerialization-objects.

    Returns:
        (list[TripleListSerialization[AbstractTriple]]):    a list with TripleList Serialization-objects.
                                                            Each of these objects contains information about
                                                            a model of entities and relationships: date and
                                                            time of creation, source-information, the list of
                                                            triples itself.
    '''
    # we need to use explicite types here so that pydantic knows which model to use
    # however static type checkers cannot infer the correct type since it depends on
    # the name of a folder which is only known at runtime. Therfore, we silence type-checking
    response_serial_list: list[TripleListSerialization[AbstractTriple]] = []
    for response in load_folder.glob('*.json'):
        response_serial_list.append(TripleListSerialization[Triple].load(str(response))) # type: ignore
    return response_serial_list


def get_llm_and_prompt_names(root_folder: Path) -> tuple[list[str], list[str]]:
    '''Provides the names of the used prompts and llms in the folder system represented by the given root-folder.
    This function assumes that the first level below the root-folder provides the prompt-names and the second level
    below provides the llms' names. Therefore it is tightly coupled to the special research interest of this thesis.

    Args:
        root_folder (Path): a directory containing subfolders named after prompts which contain subfolders named after llms

    Returns:
        (tuple[list[str], list[str]]):  tuple with a list of all used prompt-names and a list of all used llm-names. The lists
                                        are sorted alphabetically
    '''
    prompt_names = [prompt_folder.parts[-1] for prompt_folder in root_folder.iterdir() if prompt_folder.is_dir()]
    prompt_names.sort()
    if len(prompt_names) > 0:
        llm_names = [llm_folder.parts[-1] for llm_folder in list(root_folder.iterdir())[0].iterdir() if llm_folder.is_dir()]
    else:
        llm_names = []
    llm_names.sort()
    return (prompt_names, llm_names)
