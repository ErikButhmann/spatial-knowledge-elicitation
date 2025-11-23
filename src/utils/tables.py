from pathlib import Path
from typing import Type

from src.evaluation.interfaces import ModelComparison
from src.serialization.result_serialization import EvalSerialization
from src.utils.folder_system import get_llm_and_prompt_names
from src.utils.llm_lookup import LLM_LOOKUP


def create_binary_classification_table(root_folder: Path, 
                     output_location: Path,
                     eval_techniques: list[Type[ModelComparison]],
                     print_std_dev: bool = True,
                     relationship: str = 'overall',
                     round_decimal: int = 2) -> None:
    '''Creates a latex table that gives and overview of the results of the binary classification metrics for one case study.
    Output file (a tex-file) can be specified to include it in a tex-project automatically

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
                eval_result = EvalSerialization.load(str(root_folder / 'evaluation' / 'bin_class' / prompt_name / llm_name / (eval + '_' + prompt_name + '_' + llm_name + '.json')))
                if relationship == 'overall':
                    mean_val = round_value(getattr(eval_result.mean, relationship), round_decimal)
                    std_dev_val = round_value(getattr(eval_result.std_dev, relationship), round_decimal)
                else:
                    # if the table is requested for a specific relation we first have to access the relationships mapping
                    mean_val = round_value(eval_result.mean.relationships[relationship], round_decimal)
                    std_dev_val = round_value(eval_result.std_dev.relationships[relationship], round_decimal)

                # append to value list
                data_dict[eval].append((mean_val, std_dev_val))
    
    # get indexes with best values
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
    table = '\\begin{{tabularx}}{{\\textwidth}}{{{}}} \n\\toprule \n'.format('l'*2 + 'X'*len(eval_technique_names))

    # using abbreviations for long eval names
    abrr_dict = {'FalseNegativeRate': '\\gls{fnr}', 'FalsePositiveRate': '\\gls{fpr}', 'TrueNegativeRate': '\\gls{tnr}'}

    # adding column headers. We have to use multicolumn if we want to show mean and std_dev
    if print_std_dev:
        table += 'Prompt Type & \\gls{llm} & ' + ' & '.join([abrr_dict.get(eval_name, eval_name) for eval_name in eval_technique_names]) + ' \\\\'
    else:
        table += 'Prompt Type & \\gls{llm} & ' + ' & '.join([abrr_dict.get(eval_name, eval_name) for eval_name in eval_technique_names]) + ' \\\\'

    for row, llm_name in enumerate(llm_names_table_entries):
        row_entry = ''
        if row % len(llm_names) == 0:
            # inserting multirow to avoid repeats of prompty types
            row_entry += '\\midrule\n\\multirow[t]{{{0}}}{{2em}}{{{1}}}'.format(len(llm_names), prompt_names[row // len(llm_names)][:-6])
        else:
            row_entry += '\n'

        # adding current llm_name
        row_entry += ' & ' + LLM_LOOKUP[llm_name]['label_name'] + ' '

        # adding evaluation result, adding bold if it is the best value
        for eval in eval_technique_names:
            if row in best_value_index[eval]:
                if print_std_dev:
                    row_entry += '& \\textbf{{{mean}}} $\\pm$ {std_dev} '.format(mean=replace_None(data_dict[eval][row][0]), std_dev=replace_None(data_dict[eval][row][1]))
                else:
                    row_entry += '& \\textbf{{{mean}}} '.format(mean=replace_None(data_dict[eval][row][0]))
            else:
                if print_std_dev:
                    row_entry += '& {mean} $\\pm$ {std_dev} '.format(mean=replace_None(data_dict[eval][row][0]), std_dev=replace_None(data_dict[eval][row][1]))
                else:
                    row_entry += '& {mean} '.format(mean=replace_None(data_dict[eval][row][0]))

        # adding line ending
        row_entry += '\\\\'

        table = table + row_entry
    
    table += '\n\\bottomrule\n\\end{tabularx}'


    ### write table to file
    with open(output_location, mode='w') as f:
        f.write(table)


def create_case_studies_binary_classification_table(root_folders: list[Path], 
                     output_location: Path,
                     eval_technique: Type[ModelComparison],
                     print_std_dev: bool = True,
                     relationship: str = 'overall',
                     round_decimal: int = 2) -> None:
    '''Creates a latex table that gives and overview of the results of the binary classification metrics.
    Each column holds the values for the specified relationship for one case-study, which are determined by
    the input folders.
    Output file (a tex-file) can be specified to include it in a tex-project automatically

    Args:
        root_folders (list[Path]):                      path to the root folders where elicitation results
                                                        and evaluation results for different case studies are stored
                                                        Each case study will be a column.
        output_location (Path):                         the output file to store the table. Must end with .tex
        eval_technique (Type[ModelComparison]):         evaluation technique to show in the table. There must be results
                                                        for them in the specified root folders.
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
    prompt_names, llm_names = get_llm_and_prompt_names(root_folders[0] / 'elicitation')
    case_study_names = [case_study.parts[-1] for case_study in root_folders]


    ## load the data from the eval results
    # data_dict is a dictionary which holds a list of tuples for each case study
    # each tuple represents the mean and the standard deviation value. First entry is mean
    # second entry is std_dev. The value pairs are ordered based on llm-order
    data_dict: dict[str, list[tuple[float|None, float|None]]] = {case_study:[] for case_study in case_study_names}
    for prompt_name in prompt_names:
        for llm_name in llm_names:
            for case_study_folder in root_folders:
                try:
                    eval_result = EvalSerialization.load(str(case_study_folder / 'evaluation' / 'bin_class' / prompt_name / llm_name / (eval_technique.__name__ + '_' + prompt_name + '_' + llm_name + '.json')))
                    if relationship == 'overall':
                        mean_val = round_value(getattr(eval_result.mean, relationship), round_decimal)
                        std_dev_val = round_value(getattr(eval_result.std_dev, relationship), round_decimal)
                    else:
                        # if the table is requested for a specific relation we first have to access the relationships mapping
                        mean_val = round_value(eval_result.mean.relationships[relationship], round_decimal)
                        std_dev_val = round_value(eval_result.std_dev.relationships[relationship], round_decimal)

                    # append to value list
                    data_dict[case_study_folder.parts[-1]].append((mean_val, std_dev_val))
                except(FileNotFoundError):
                    data_dict[case_study_folder.parts[-1]].append((None, None))
    
    # get indexes with best values
    best_value_index: dict[str, list[int]] = {case_study:get_best_value_index(case_study, value_list) for case_study, value_list in data_dict.items()}

    ### create string with table
    # in the result we want to have each llm name for each prompt type, therefore we multiply the llm names
    # the length of the resulting list must be the same as each list length in the data dict since each entry
    # in these lists corresponds to one llm
    llm_names_table_entries = llm_names * len(prompt_names)
    for case_study, data_list in data_dict.items():
        if not len(data_list) == len(llm_names_table_entries):
            # maybe this case is impossible, but keeping it for security
            raise AssertionError('Number of llm name rows {} does not match number of data rows {} for metric {}'.format(len(llm_names_table_entries), len(data_list), case_study))

    # first table rows
    if print_std_dev:
        # we have two cols for each metric (one mean and one std_dev)
        col_count = 2+(2*len(case_study_names))
    else:
        # only one col for each metric
        col_count = 2+len(case_study_names)
    table = '\\begin{{tabularx}}{{\\textwidth}}{{{}}} \n\\toprule \n'.format('l'*2 + 'X'*len(case_study_names))

    # using abbreviations for long eval names
    abrr_dict = {'FalseNegativeRate': '\\gls{fnr}', 'FalsePositiveRate': '\\gls{fpr}', 'TrueNegativeRate': '\\gls{tnr}'}

    # adding column headers. We have to use multicolumn if we want to show mean and std_dev
    if print_std_dev:
        table += 'Prompt & \\gls{llm} & ' + ' & '.join([abrr_dict.get(case_study_name, case_study_name) for case_study_name in case_study_names]) + ' \\\\'
    else:
        table += 'Prompt & \\gls{llm} & ' + ' & '.join([abrr_dict.get(case_study_name, case_study_name) for case_study_name in case_study_names]) + ' \\\\'

    for row, llm_name in enumerate(llm_names_table_entries):
        row_entry = ''
        if row % len(llm_names) == 0:
            # inserting multirow to avoid repeats of prompt types
            row_entry += '\\midrule\n\\multirow[t]{{{0}}}{{2em}}{{{1}}}'.format(len(llm_names), prompt_names[row // len(llm_names)][:-6])
        else:
            row_entry += '\n'

        # adding current llm_name
        row_entry += ' & ' + LLM_LOOKUP[llm_name]['label_name'] + ' '

        # adding evaluation result, adding bold if it is the best value
        for case_study in case_study_names:
            if row in best_value_index[case_study]:
                if print_std_dev:
                    row_entry += '& \\textbf{{{mean}}} $\\pm$ {std_dev} '.format(mean=replace_None(data_dict[case_study][row][0]), std_dev=replace_None(data_dict[case_study][row][1]))
                else:
                    row_entry += '& \\textbf{{{mean}}} '.format(mean=replace_None(data_dict[case_study][row][0]))
            else:
                if print_std_dev:
                    row_entry += '& {mean} $\\pm$ {std_dev} '.format(mean=replace_None(data_dict[case_study][row][0]), std_dev=replace_None(data_dict[case_study][row][1]))
                else:
                    row_entry += '& {mean} '.format(mean=replace_None(data_dict[case_study][row][0]))

        # adding line ending
        row_entry += '\\\\'

        table = table + row_entry
    
    table += '\n\\bottomrule\n\\end{tabularx}'


    ### write table to file
    with open(output_location, mode='w') as f:
        f.write(table)


def create_consistency_table(root_folder: Path, 
                            output_location: Path,
                            print_std_dev: bool = True,
                            round_decimal: int = 2,
                            prompts: list[str] = [],
                            constraints: list[str] = []) -> None:
    '''Creates a latex table that gives and overview of the consistency results. Therefore, it accesses
    consistency results of the conditional violation metric. Prints mean valus and standard deviations by
    default. Uses all relationships and the overall value.

    Args:
        root_folder (Path):                             path to the root folder where elicitation results
                                                        and evaluation results are stored
        output_location (Path):                         the output file to store the table. Must end with .tex
        print_std_dev (bool):                           if standard deviation values should be printed in addition
                                                        to the mean values for each relationship
        round_decimal (int)                             decimal digit to round to
        prompts (list[str]):                            list of prompts to use in the table. Default is an empty list.
                                                        This means that all prompts that exist in the given root-folder
                                                        will be used. The prompt names must match the prompt names used
                                                        during elicitation.
        constraints (list[str]):                        a list of strings that indicate which constraints to use in the
                                                        resulting table. The names of all results in the root_folder are
                                                        checked against the strings in this list. Only those constraint names
                                                        that contain one of the list's strings will be part of the output table.
                                                        Default is an empty list that indicates that all constraints are considered.
    '''
    if not str(output_location.parts[-1]).endswith('.tex'):
        raise ValueError('Output file for table must be a .tex file.')

    # get names of prompts, llms, and eval-techniques
    # prompt and llm names are sorted
    prompt_names, llm_names = get_llm_and_prompt_names(root_folder / 'elicitation')
    if len(prompts) != 0:
        prompt_names = prompts
        prompt_names.sort()
    
    ## load the data from the eval results
    # data_dict is a dictionary which holds a list of tuples for each relationship
    # each tuple represents the mean, the standard deviation, and the number of data points 
    # used to calculate these. First entry is mean second entry is std_dev. Third entry
    # is the number of data points. The value triples are ordered based on llm-order
    data_dict: dict[str, list[tuple[float|None, float|None, float]]] = {}
    for prompt_name in prompt_names:
        for llm_name in llm_names:
            eval_result = EvalSerialization.load(str(root_folder / 'evaluation' / 'consistency' / prompt_name / llm_name / ('ConditionalViolation_' + prompt_name + '_' + llm_name + '.json')))
            
            # adding overall values
            overall_mean_val = round_value(eval_result.mean.overall, round_decimal)
            overall_std_dev_val = round_value(eval_result.std_dev.overall, round_decimal)
            overall_data_count = int(eval_result.pop - eval_result.count_None.overall)

            if 'overall' not in data_dict.keys():
                data_dict['overall'] = [(overall_mean_val, overall_std_dev_val, overall_data_count)]
            else:
                data_dict['overall'].append((overall_mean_val, overall_std_dev_val, overall_data_count))
            
            # adding relationship values
            for rela_name in eval_result.mean.relationships:
                if len(constraints) == 0 or any([constraint_part in rela_name for constraint_part in constraints]):
                    rela_mean_val = round_value(eval_result.mean.relationships[rela_name], round_decimal)
                    rela_std_dev_val = round_value(eval_result.std_dev.relationships[rela_name], round_decimal)
                    rela_data_count = int(eval_result.pop - eval_result.count_None.relationships[rela_name])
                    if rela_name not in data_dict.keys():
                        data_dict[rela_name] = [(rela_mean_val, rela_std_dev_val, rela_data_count)]
                    else:
                        data_dict[rela_name].append((rela_mean_val, rela_std_dev_val, rela_data_count))

    # get indexes with best values
    best_value_index: dict[str, list[int]] = {rela_name:get_best_value_index('ConditionalViolation', [(entry[0], entry[1]) for entry in value_list]) for rela_name, value_list in data_dict.items()}

    ### create string with table
    # in the result we want to have each llm name for each prompt type (if we use more than one prompt)
    # therefore we multiply the llm names with the len of the prompt names list
    # the length of the resulting list must be the same as each list length in the data dict since each entry
    # in these lists corresponds to one llm
    llm_names_table_entries = llm_names * len(prompt_names)
    for rela, data_list in data_dict.items():
        if not len(data_list) == len(llm_names_table_entries):
            # maybe this case is impossible, but keeping it for security
            raise AssertionError('Number of llm name rows {} does not match number of data rows {} for relationship {}'.format(len(llm_names_table_entries), len(data_list), rela))
    
    # creating list with names of relationships. These will be used as column headers
    rela_names = ['overall']
    data_dict_keys = set(data_dict.keys())
    data_dict_keys.remove('overall')
    rela_names.extend(sorted(data_dict_keys))

    # first table rows
    if print_std_dev:
        # we have two cols for each metric (one mean and one std_dev)
        col_count = 2+(2*len(rela_names))
    else:
        # only one col for each metric
        col_count = 2+len(rela_names)
    table = '\\begin{{tabularx}}{{\\textwidth}}{{{}}} \n\\toprule \n'.format('ll' + 'X'*len(rela_names))

    # adding column headers. We have to use multicolumn if we want to show mean and std_dev
    if print_std_dev:
        table += 'Prompt & LLM & ' + ' & '.join([rela_name for rela_name in rela_names]) + ' \\\\'
    else:
        table += 'Prompt & LLM & ' + ' & '.join([rela_name for rela_name in rela_names]) + ' \\\\'

    for row, llm_name in enumerate(llm_names_table_entries):
        row_entry = ''
        if row % len(llm_names) == 0:
            # inserting multirow to avoid repeats of prompty types
            row_entry += '\\midrule\n\\multirow[t]{{{0}}}{{2em}}{{{1}}}'.format(len(llm_names), prompt_names[row // len(llm_names)][:-6])
        else:
            row_entry += '\n'

        # adding current llm_name
        row_entry += ' & ' + LLM_LOOKUP[llm_name]['label_name'] + ' '

        # adding evaluation result, adding bold if it is the best value
        for rela_name in rela_names:
            if row in best_value_index[rela_name]:
                if print_std_dev:
                    row_entry += '& \\textbf{{{mean}}} $\\pm$ {std_dev} ({count}) '.format(mean=replace_None(data_dict[rela_name][row][0]), std_dev=replace_None(data_dict[rela_name][row][1]), count=data_dict[rela_name][row][2])
                else:
                    row_entry += '& \\textbf{{{mean}}} ({count}) '.format(mean=replace_None(data_dict[rela_name][row][0]), count=data_dict[rela_name][row][2])
            else:
                if print_std_dev:
                    row_entry += '& {mean} $\\pm$ {std_dev} ({count}) '.format(mean=replace_None(data_dict[rela_name][row][0]), std_dev=replace_None(data_dict[rela_name][row][1]), count=data_dict[rela_name][row][2])
                else:
                    row_entry += '& {mean} ({count}) '.format(mean=replace_None(data_dict[rela_name][row][0]), count=data_dict[rela_name][row][2])

        # adding line ending
        row_entry += '\\\\'

        table = table + row_entry
    
    table += '\n\\bottomrule\n\\end{tabularx}'


    ### write table to file
    with open(output_location, mode='w') as f:
        f.write(table)

def create_case_studies_consistency_table(root_folders: list[Path], 
                                        output_location: Path,
                                        print_std_dev: bool = True,
                                        round_decimal: int = 2,
                                        prompts: list[str] = []) -> None:
    '''Creates a latex table that gives and overview of the consistency results per case study. Therefore, it accesses
    consistency results of the conditional violation metric. Prints mean valus and standard deviations by
    default. Only provides the overall value for each case study.

    Args:
        root_folders (list[Path]):                      paths to the root folder where elicitation results
                                                        and evaluation results are stored
        output_location (Path):                         the output file to store the table. Must end with .tex
        print_std_dev (bool):                           if standard deviation values should be printed in addition
                                                        to the mean values for each relationship
        round_decimal (int)                             decimal digit to round to
        prompts (list[str]):                            list of prompts to use in the table. Default is an empty list.
                                                        This means that all prompts that exist in the given root-folder
                                                        will be used. The prompt names must match the prompt names used
                                                        during elicitation.
    '''
    if not str(output_location.parts[-1]).endswith('.tex'):
        raise ValueError('Output file for table must be a .tex file.')

    # get names of prompts, llms, and eval-techniques
    # prompt and llm names are sorted
    prompt_names, llm_names = get_llm_and_prompt_names(root_folders[0] / 'elicitation')
    if len(prompts) != 0:
        prompt_names = prompts
        prompt_names.sort()
    case_study_names = [case_study.parts[-1] for case_study in root_folders]
    
    ## load the data from the eval results
    # data_dict is a dictionary which holds a list of tuples for each relationship
    # each tuple represents the mean, the standard deviation, and the number of data points 
    # used to calculate these. First entry is mean second entry is std_dev. Third entry
    # is the number of data points. The value triples are ordered based on llm-order
    data_dict: dict[str, list[tuple[float|None, float|None]]] = {case_study:[] for case_study in case_study_names}
    for prompt_name in prompt_names:
        for llm_name in llm_names:
            for case_study_folder in root_folders:
                try:
                    eval_result = EvalSerialization.load(str(case_study_folder / 'evaluation' / 'consistency' / prompt_name / llm_name / ('ConditionalViolation_' + prompt_name + '_' + llm_name + '.json')))
            
                    # adding overall values
                    overall_mean_val = round_value(eval_result.mean.overall, round_decimal)
                    overall_std_dev_val = round_value(eval_result.std_dev.overall, round_decimal)

                    data_dict[case_study_folder.parts[-1]].append((overall_mean_val, overall_std_dev_val))
                except(FileNotFoundError):
                    data_dict[case_study_folder.parts[-1]].append((None, None))

    # get indexes with best values
    best_value_index: dict[str, list[int]] = {case_study_name:get_best_value_index('ConditionalViolation',value_list) for case_study_name, value_list in data_dict.items()}

    ### create string with table
    # in the result we want to have each llm name for each prompt type (if we use more than one prompt)
    # therefore we multiply the llm names with the len of the prompt names list
    # the length of the resulting list must be the same as each list length in the data dict since each entry
    # in these lists corresponds to one llm
    llm_names_table_entries = llm_names * len(prompt_names)
    for case_study, data_list in data_dict.items():
        if not len(data_list) == len(llm_names_table_entries):
            # maybe this case is impossible, but keeping it for security
            raise AssertionError('Number of llm name rows {} does not match number of data rows {} for case study {}'.format(len(llm_names_table_entries), len(data_list), case_study))

    # first table rows
    if print_std_dev:
        # we have two cols for each metric (one mean and one std_dev)
        col_count = 2+(2*len(case_study_names))
    else:
        # only one col for each metric
        col_count = 2+len(case_study_names)
    table = '\\begin{{tabularx}}{{\\textwidth}}{{{}}} \n\\toprule \n'.format('ll' + 'X'*len(case_study_names))

    # adding column headers. We have to use multicolumn if we want to show mean and std_dev
    if print_std_dev:
        table += 'Prompt & LLM & ' + ' & '.join([case_study for case_study in case_study_names]) + ' \\\\'
    else:
        table += 'Prompt & LLM & ' + ' & '.join([case_study for case_study in case_study_names]) + ' \\\\'

    for row, llm_name in enumerate(llm_names_table_entries):
        row_entry = ''
        if row % len(llm_names) == 0:
            # inserting multirow to avoid repeats of prompty types
            row_entry += '\\midrule\n\\multirow[t]{{{0}}}{{2em}}{{{1}}}'.format(len(llm_names), prompt_names[row // len(llm_names)][:-6])
        else:
            row_entry += '\n'

        # adding current llm_name
        row_entry += ' & ' + LLM_LOOKUP[llm_name]['label_name'] + ' '

        # adding evaluation result, adding bold if it is the best value
        for case_study in case_study_names:
            if row in best_value_index[case_study]:
                if print_std_dev:
                    row_entry += '& \\textbf{{{mean}}} $\\pm$ {std_dev} '.format(mean=replace_None(data_dict[case_study][row][0]), std_dev=replace_None(data_dict[case_study][row][1]))
                else:
                    row_entry += '& \\textbf{{{mean}}} '.format(mean=replace_None(data_dict[case_study][row][0]))
            else:
                if print_std_dev:
                    row_entry += '& {mean} $\\pm$ {std_dev} '.format(mean=replace_None(data_dict[case_study][row][0]), std_dev=replace_None(data_dict[case_study][row][1]))
                else:
                    row_entry += '& {mean} '.format(mean=replace_None(data_dict[case_study][row][0]))

        # adding line ending
        row_entry += '\\\\'

        table = table + row_entry
    
    table += '\n\\bottomrule\n\\end{tabularx}'


    ### write table to file
    with open(output_location, mode='w') as f:
        f.write(table)


def round_value(val: float|None, round_decimal: int) -> float|None:
    '''Helper function for table creation. Reduces number of lines in table functions.
    Rounds a given float to the specified decimal digit. Checks if the float is None first
    and returns None if the float is None.

    Args:
        val (float): the value to round
        round_decimal (int): the decimal digit to round to

    Returns:
        (float|None): the rounded float or None if the input float was None
    '''
    if val is None:
        return val
    else:
        return round(val, round_decimal)


def get_best_value_index(eval: str, value_list: list[tuple[float|None, float|None]]) -> list[int]:
    '''helper function that provides a list with the indexes of the best mean values.
    Note that for some evaluation methods the smallest value is the best value while for
    other methods the largest value is the best if statistical measure is 'mean'.

    Args:
        eval (str):                                         name of the evaluation metric that calculated
                                                            the values in value_list. This influences if
                                                            small or high values are recognized as the best
                                                            values (e.g. for metrics starting with 'False'
                                                            the best values will be a small value)
        value_list (list[tuple[float|None, float|None]]):   list of tuples. The first entry of the tuples
                                                            is the mean value, the second entry is the standard
                                                            deviation.

    Returns:
        (list[int]): list of integers. The integers are the indeces of the best values.
                     Often this list might have a lenght of one since there is only one best value
                     but for ties all indeces of the best values are returned
    '''
    if eval.startswith('False') or eval.startswith('ConditionalViolation'):
        value_list_rep = [999 if val[0] is None else val[0] for val in value_list]
        min_val = min(value_list_rep)
        return [index for index, val in enumerate(value_list_rep) if val == min_val]
    else:
        value_list_rep = [-999 if val[0] is None else val[0] for val in value_list]
        max_val = max(value_list_rep)
        return [index for index, val in enumerate(value_list_rep) if val == max_val]


def replace_None(input: float|None, replacement: str = '-') -> str:
    '''Helper function. Allows to prevent that None will be printed in a table because this consumes much space.
    If the input is None this function returns - instead. Otherwise a string representation of the input will
    be returned.

    Args:
        input:      the input to check for None
        replacemtn: the string to print instead of None. Default is "-"

    Returns:
        (str): string representation of the input or if input is None, the given replacement
    '''
    if input is None:
        return replacement
    else:
        return str(input)
