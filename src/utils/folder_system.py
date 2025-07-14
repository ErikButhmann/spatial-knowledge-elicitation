from collections.abc import Iterable
import pathlib as pl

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
            |-rq1
                |-prompt1
                    |-llm1
                    |-llm2
                    ...
                |-prompt2
                    ...
                ...
            |-rq2
                |-llm1
                |-llm2
                ...
            |-rq3
                |-prompt1
                |-prompt2
                ...
    This function is tightly coupled to the special research interests of this thesis.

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
    r = pl.Path(root)
    end_folders = []
    end_folders.extend([r / 'elicitation' / prompt / llm for llm in llms for prompt in prompts])
    end_folders.extend([r / 'evaluation' / 'rq1' / prompt / llm for llm in llms for prompt in prompts])
    end_folders.extend([r / 'evaluation' / 'rq2' / llm for llm in llms])
    end_folders.extend([r / 'evaluation' / 'rq3' / prompt for prompt in prompts])
    end_folders.append(r / 'ground_truth')
    for f in end_folders:
        f.mkdir(parents=True)
