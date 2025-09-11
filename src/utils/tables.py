from pathlib import Path
from typing import Type

from src.evaluation.interfaces import ModelComparison
from src.serialization.result_serialization import EvalSerialization
from src.utils.folder_system import get_llm_and_prompt_names
from src.utils.llm_lookup import LLM_LOOKUP


def create_rq1_table(root_folder: Path, 
                     output_location: Path,
                     eval_techniques: list[Type[ModelComparison]],
                     print_std_dev: bool = True,
                     relationship: str = 'overall',
                     round_decimal: int = 2) -> None:
    '''Creates a latex table that gives and overview of the results of rq1. Output file (a tex-file) can be
    specified to include it in a tex-project automatically

    Args:
        root_folder (Path):                             path to the root folder where elicitation results
                                                        and evaluation results are stored
        output_location (Path):                         the output file to store the table. Must end with .tex
        eval_techniques (list[Type[ModelComparison]]):  list of evaluation techniques which will be columns
                                                        in the table. There must be results for them in the
                                                        specified root folder.
        print_std_dev (bool):                           if standard deviation values should be printed in addition
                                                        to the mean values for each evaluation metric
        relationship (str):                             denotes the relation to build the table for. If not specified
                                                        'overall' is used as a default resulting in a table with the
                                                        overall values.
        round_decimal (int)                             decimal digit to round to
    '''
    if not str(output_location.parts[-1]).endswith('.tex'):
        raise ValueError('Output file for table must be a .tex file.')

    # get names of prompts, llms, and eval-techniques
    # prompt and llm names are sorted
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder / 'elicitation')
    eval_technique_names = [eval.__name__ for eval in eval_techniques]


    ## load the data from the eval results
    # data_dict is a dictionary which holds a list of tuples for each evaluation metric
    # each tuple represents the mean and the standard deviation value. First entry is mean
    # second entry is std_dev. The value pairs are ordered based on llm-order
    data_dict: dict[str, list[tuple[float|None, float|None]]] = {eval:[] for eval in eval_technique_names}
    for prompt_name in prompt_names:
        for llm_name in llm_names:
            for eval in eval_technique_names:
                eval_result = EvalSerialization.load(str(root_folder / 'evaluation' / 'rq1' / prompt_name / llm_name / (eval + '_' + prompt_name + '_' + llm_name + '.json')))
                if relationship == 'overall':
                    mean_val = getattr(eval_result.mean, relationship)
                    std_dev_val = getattr(eval_result.std_dev, relationship)
                else:
                    # if the table is requested for a specific relation we first have to access the relationships mapping
                    mean_val = eval_result.mean.relationships[relationship]
                    std_dev_val = eval_result.std_dev.relationships[relationship]

                # round values and take care for possible Nones
                if mean_val is not None:
                    mean_val = round(mean_val, round_decimal)
                if std_dev_val is not None:
                    std_dev_val = round(std_dev_val, round_decimal)

                # append to value list
                data_dict[eval].append((mean_val, std_dev_val))
    
    # get indexes with best values
    def get_best_value_index(eval: str, value_list: list[tuple[float|None, float|None]]) -> list[int]:
        '''helper function that provides a list with the indexes of the best mean values.
        Note that for some evaluation methods the smallest value is the best value while for
        other methods the largest value is the best if statistical measure is 'mean'.
        If the statistical measure is 'std_dev' the smallest value is always the best.
        '''
        if eval.startswith('False'):
            value_list_rep = [999 if val[0] is None else val[0] for val in value_list]
            min_val = min(value_list_rep)
            return [index for index, val in enumerate(value_list_rep) if val == min_val]
        else:
            value_list_rep = [-999 if val[0] is None else val[0] for val in value_list]
            max_val = max(value_list_rep)
            return [index for index, val in enumerate(value_list_rep) if val == max_val]
    best_value_index: dict[str, list[int]] = {eval:get_best_value_index(eval, value_list) for eval, value_list in data_dict.items()}

    ### create string with table
    # in the result we want to have each llm name for each prompt type, therefore we multiply the llm names
    # the length of the resulting list must be the same as each list length in the data dict since each entry
    # in these lists corresponds to one llm
    llm_names_table_entries = llm_names * len(prompt_names)
    for eval, data_list in data_dict.items():
        if not len(data_list) == len(llm_names_table_entries):
            # maybe this case is impossible, but keeping it for security
            raise AssertionError('Number of llm name rows {} does not match number of data rows {} for metric {}'.format(len(llm_names_table_entries), len(data_list), eval))

    # first table rows
    if print_std_dev:
        # we have two cols for each metric (one mean and one std_dev)
        col_count = 2+(2*len(eval_technique_names))
    else:
        # only one col for each metric
        col_count = 2+len(eval_technique_names)
    table = '\\begin{{tabular}}{{{}}} \n\\toprule \n'.format('l'*col_count)

    # using abbreviations for long eval names
    abrr_dict = {'FalseNegativeRate': '\\gls{fnr}', 'FalsePositiveRate': '\\gls{fpr}', 'TrueNegativeRate': '\\gls{tnr}'}

    # adding column headers. We have to use multicolumn if we want to show mean and std_dev
    if print_std_dev:
        table += 'Prompt Type & \\gls{llm} & ' + ' & '.join(['\\multicolumn{2}{c}{' + abrr_dict.get(eval_name, eval_name) + '}' for eval_name in eval_technique_names]) + ' \\\\'
    else:
        table += 'Prompt Type & \\gls{llm} & ' + ' & '.join([abrr_dict.get(eval_name, eval_name) for eval_name in eval_technique_names]) + ' \\\\'

    for row, llm_name in enumerate(llm_names_table_entries):
        row_entry = ''
        if row % len(llm_names) == 0:
            # inserting multirow to avoid repeats of prompty types
            row_entry += '\\midrule\n\\multirow[t]{{{0}}}{{4em}}{{{1}}}'.format(len(llm_names), prompt_names[row // len(llm_names)][:-6])
        else:
            row_entry += '\n'

        # adding current llm_name
        row_entry += ' & ' + LLM_LOOKUP[llm_name]['label_name'] + ' '

        # adding evaluation result, adding bold if it is the best value
        for eval in eval_technique_names:
            if row in best_value_index[eval]:
                if print_std_dev:
                    row_entry += '& \\textbf{{{mean}}} & $\\pm$ {std_dev} '.format(mean=data_dict[eval][row][0], std_dev=data_dict[eval][row][1])
                else:
                    row_entry += '& \\textbf{{{mean}}} '.format(mean=data_dict[eval][row][0])
            else:
                if print_std_dev:
                    row_entry += '& {mean} & $\\pm$ {std_dev} '.format(mean=data_dict[eval][row][0], std_dev=data_dict[eval][row][1])
                else:
                    row_entry += '& {mean} '.format(mean=data_dict[eval][row][0])

        # adding line ending
        row_entry += '\\\\'

        table = table + row_entry
    
    table += '\n\\bottomrule\n\\end{tabular}'


    ### write table to file
    with open(output_location, mode='w') as f:
        f.write(table)
