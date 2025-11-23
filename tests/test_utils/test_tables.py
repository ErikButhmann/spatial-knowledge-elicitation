import pytest
from pytest_lazy_fixtures import lf

from pathlib import Path

from src.evaluation.eval_data_types import EvalReport
from src.evaluation.binary_classification import Accuracy, FalsePositiveRate, Precision
from src.serialization.result_serialization import EvalSerialization, ModelSource
from src.utils.tables import create_binary_classification_table, create_consistency_table, create_case_studies_binary_classification_table
from src.utils.folder_system import create_folder_system

# general fixtures
@pytest.fixture
def prompt_llm_names() -> tuple[list[str], list[str]]:
    # prompts have strange names because create_binary_classification_table omits trailing characters to avoid
    # long prompt names (original prompts have names like BoolPrompt or ClozePrompt)
    return (['prompt1Prompt', 'prompt2Prompt'], ['gpt-5-mini-nt', 'qwen3-235b-a22b'])

@pytest.fixture
def dummy_model_source() -> ModelSource:
    '''dummy model source without meaningful entries (not needed for these tests)
    '''
    return ModelSource(source_name='', prompt_type='')


# create_binary_classification_table table fixtures
@pytest.fixture
def eval_results_binary_classification(dummy_model_source) -> list[EvalSerialization]:
    '''structure of EvalSerializations to save and load
    '''
    eval_acc_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.0123, relationships={'within': 0.4356, 'disjoint': 0.11111}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.7758, relationships={'within': 0.8888, 'disjoint': 0.5334}),
                              median=EvalReport(eval_name='Accuracy', overall=0.8232, relationships={'within': 0.979, 'disjoint': 0.9648}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=None, relationships={'within': None, 'disjoint': None}), 
                              mean=EvalReport(eval_name='Precision', overall=None, relationships={'within': 0.2114, 'disjoint': 0.3121}),
                              median=EvalReport(eval_name='Precision', overall=None, relationships={'within': 0.5687, 'disjoint': 0.2412}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.234, relationships={'within': 0.8457, 'disjoint': 0.0247}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.487, relationships={'within': 0.4457, 'disjoint': 0.3648}),
                              median=EvalReport(eval_name='FalsePositiveRate', overall=0.6322, relationships={'within': 0.1288, 'disjoint': 0.1863}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.2854, relationships={'within': 0.2315, 'disjoint': 0.1458}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.968, relationships={'within': 0.6478, 'disjoint': 0.5214}),
                              median=EvalReport(eval_name='Accuracy', overall=0.4222, relationships={'within': 0.4677, 'disjoint': 0.5333}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=0.148, relationships={'within': 0.1234, 'disjoint': 0.0897}), 
                              mean=EvalReport(eval_name='Precision', overall=0.5784, relationships={'within': 0.2345, 'disjoint': 0.9878}),
                              median=EvalReport(eval_name='Precision', overall=0.8733, relationships={'within': 0.4322, 'disjoint': 0.0453}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.1258, relationships={'within': 0.1234, 'disjoint': 0.0124}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.7841, relationships={'within': 0.01237, 'disjoint': 0.3478}),
                              median=EvalReport(eval_name='FalsePositiveRate', overall=0.6522, relationships={'within': 0.3766, 'disjoint': 0.9322}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.3458, relationships={'within': 0.5427, 'disjoint': 0.0213}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.2354, relationships={'within': 0.7854, 'disjoint': 0.25}),
                              median=EvalReport(eval_name='Accuracy', overall=0.1833, relationships={'within': 0.7643, 'disjoint': 0.25}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=0.458, relationships={'within': 0.5687, 'disjoint': 0.9687}), 
                              mean=EvalReport(eval_name='Precision', overall=0.9874, relationships={'within': 0.8974, 'disjoint': 0.9684}),
                              median=EvalReport(eval_name='Precision', overall=0.766, relationships={'within': 0.3322, 'disjoint': 0.6433}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.6874, relationships={'within': 0.3254, 'disjoint': 0.00234}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.05784, relationships={'within': 0.08964, 'disjoint': 0.85}),
                              median=EvalReport(eval_name='FalsePositiveRate', overall=0.1444, relationships={'within': 0.0688, 'disjoint': 0.0223}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.12384, relationships={'within': 0.7854, 'disjoint': 0.1254}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.7686, relationships={'within': 0.4327, 'disjoint': 0.86964}),
                              median=EvalReport(eval_name='Accuracy', overall=0.4333, relationships={'within': 0.6544, 'disjoint': 0.9843}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=0.2238, relationships={'within': 0.0124, 'disjoint': 0.1529}), 
                              mean=EvalReport(eval_name='Precision', overall=0.9877, relationships={'within': 0.4568, 'disjoint': 0.8769}),
                              median=EvalReport(eval_name='Precision', overall=0.543, relationships={'within': 0.1297, 'disjoint': 0.7666}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.02547, relationships={'within': 0.698, 'disjoint': 0.1457}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.7849, relationships={'within': 0.0355, 'disjoint': 0.01489}),
                              median=EvalReport(eval_name='FalsePositiveRate', overall=0.4549, relationships={'within': 0.0221, 'disjoint': 0.346}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    return [eval_acc_1, eval_prec_1, eval_fpr_1, eval_acc_2, eval_prec_2, eval_fpr_2, eval_acc_3, eval_prec_3, eval_fpr_3, eval_acc_4, eval_prec_4, eval_fpr_4]

@pytest.fixture
def expected_table_accuracy_mean_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.235 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_accuracy_precision_mean_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy & Precision \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 & - \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} & 0.578 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.235 & 0.987 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 & \\textbf{0.988} \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_accuracy_precision_stdev_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy & Precision \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 $\\pm$ 0.012 & - $\\pm$ - \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} $\\pm$ 0.285 & 0.578 $\\pm$ 0.148 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.235 $\\pm$ 0.346 & 0.987 $\\pm$ 0.458 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 $\\pm$ 0.124 & \\textbf{0.988} $\\pm$ 0.224 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_accuracy_mean_within() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & \\textbf{0.889} \\\\\n',
        ' & Qwen3 235b a22b & 0.648 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.785 \\\\\n',
        ' & Qwen3 235b a22b & 0.433 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_accuracy_precision_mean_disjoint() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy & Precision \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.533 & 0.312 \\\\\n',
        ' & Qwen3 235b a22b & 0.521 & \\textbf{0.988} \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.25 & 0.968 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.87} & 0.877 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_fpr_mean_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & \\gls{fpr} \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.487 \\\\\n',
        ' & Qwen3 235b a22b & 0.784 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & \\textbf{0.058} \\\\\n',
        ' & Qwen3 235b a22b & 0.785 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_fpr_accuracy_mean_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & \\gls{fpr} & Accuracy \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.487 & 0.776 \\\\\n',
        ' & Qwen3 235b a22b & 0.784 & \\textbf{0.968} \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & \\textbf{0.058} & 0.235 \\\\\n',
        ' & Qwen3 235b a22b & 0.785 & 0.769 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def eval_results_folder_bin_class(tmp_path, prompt_llm_names, eval_results_binary_classification) -> Path:
    '''saves needed eval results in needed path and returns it
    '''
    # creating folder structure
    create_folder_system(tmp_path, prompt_llm_names[0], prompt_llm_names[1])
    # saving eval serializations
    i=0
    for prompt_name in prompt_llm_names[0]:
        for llm_name in prompt_llm_names[1]:
            for _ in range(3):
                eval_results_binary_classification[i].save(str(tmp_path / 'evaluation' / 'bin_class' / prompt_name / llm_name / (eval_results_binary_classification[i].eval_name + '_' + prompt_name + '_' + llm_name + '.json')))
                i +=1
    return tmp_path


# tests
@pytest.mark.parametrize('eval_tech,print_std_dev,rela,expected', [([Accuracy], False, 'overall', lf('expected_table_accuracy_mean_overall')),
                                                               ([Accuracy, Precision], False, 'overall', lf('expected_table_accuracy_precision_mean_overall')),
                                                               ([Accuracy, Precision], True, 'overall', lf('expected_table_accuracy_precision_stdev_overall')),
                                                               ([Accuracy], False, 'within', lf('expected_table_accuracy_mean_within')),
                                                               ([Accuracy, Precision], False, 'disjoint', lf('expected_table_accuracy_precision_mean_disjoint')),
                                                               ([FalsePositiveRate], False, 'overall', lf('expected_table_fpr_mean_overall')),
                                                               ([FalsePositiveRate, Accuracy], False, 'overall', lf('expected_table_fpr_accuracy_mean_overall'))])
def test_create_binary_classification_table(eval_results_folder_bin_class, eval_tech, print_std_dev, rela, expected):
    create_binary_classification_table(root_folder = eval_results_folder_bin_class, output_location = eval_results_folder_bin_class / 'tmp_out.tex', eval_techniques = eval_tech, print_std_dev=print_std_dev, relationship=rela, round_decimal=3)
    with open(eval_results_folder_bin_class / 'tmp_out.tex', mode='r') as f:
        file_lines = f.readlines()
    assert expected == file_lines

def test_output_folder_exception(eval_results_folder_bin_class):
    with pytest.raises(ValueError):
        create_binary_classification_table(root_folder = eval_results_folder_bin_class, output_location = eval_results_folder_bin_class / 'tmp_out', eval_techniques = [Accuracy], print_std_dev=False, relationship='overall')

def test_relationship_exception(eval_results_folder_bin_class):
    with pytest.raises(KeyError):
        create_binary_classification_table(root_folder = eval_results_folder_bin_class, output_location = eval_results_folder_bin_class / 'tmp_out.tex', eval_techniques = [Accuracy], print_std_dev=False, relationship='something_wrong')


## test create_case_studies_binary_classification_table

# create second evaluation results that can be used for case studies table tests
@pytest.fixture
def eval_results_binary_classification2(dummy_model_source) -> list[EvalSerialization]:
    '''structure of EvalSerializations to save and load
    '''
    eval_acc_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.982, relationships={'within': 0.4356, 'disjoint': 0.11111}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.6332, relationships={'within': 0.8888, 'disjoint': 0.5334}),
                              median=EvalReport(eval_name='Accuracy', overall=0.1753, relationships={'within': 0.979, 'disjoint': 0.9648}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.1743, relationships={'within': 0.2315, 'disjoint': 0.1458}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.6098, relationships={'within': 0.6478, 'disjoint': 0.5214}),
                              median=EvalReport(eval_name='Accuracy', overall=0.2112, relationships={'within': 0.4677, 'disjoint': 0.5333}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.3867, relationships={'within': 0.5427, 'disjoint': 0.0213}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.1244, relationships={'within': 0.7854, 'disjoint': 0.25}),
                              median=EvalReport(eval_name='Accuracy', overall=0.2564, relationships={'within': 0.7643, 'disjoint': 0.25}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.8643, relationships={'within': 0.7854, 'disjoint': 0.1254}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.1742, relationships={'within': 0.4327, 'disjoint': 0.86964}),
                              median=EvalReport(eval_name='Accuracy', overall=0.8675, relationships={'within': 0.6544, 'disjoint': 0.9843}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    return [eval_acc_1, eval_acc_2, eval_acc_3, eval_acc_4]

@pytest.fixture
def eval_results_folder_bin_class_case_studies(tmp_path, prompt_llm_names, eval_results_binary_classification, eval_results_binary_classification2) -> Path:
    '''saves needed eval results in needed path and returns it. Creates two subfolders that represent case studies
    '''
    # creating folder structures
    create_folder_system(tmp_path / 'case_study1', prompt_llm_names[0], prompt_llm_names[1])
    create_folder_system(tmp_path / 'case_study2', prompt_llm_names[0], prompt_llm_names[1])
    # saving eval serializations
    i=0
    for prompt_name in prompt_llm_names[0]:
        for llm_name in prompt_llm_names[1]:
            for _ in range(3):
                eval_results_binary_classification[i].save(str(tmp_path / 'case_study1' / 'evaluation' / 'bin_class' / prompt_name / llm_name / (eval_results_binary_classification[i].eval_name + '_' + prompt_name + '_' + llm_name + '.json')))
                i +=1
    i=0
    for prompt_name in prompt_llm_names[0]:
        for llm_name in prompt_llm_names[1]:
            eval_results_binary_classification2[i].save(str(tmp_path / 'case_study2' / 'evaluation' / 'bin_class' / prompt_name / llm_name / (eval_results_binary_classification2[i].eval_name + '_' + prompt_name + '_' + llm_name + '.json')))
            i +=1
    return tmp_path

@pytest.fixture
def expected_table_accuracy_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llX} \n',
        '\\toprule \n',
        'Prompt & \\gls{llm} & case_study1 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 $\\pm$ 0.012 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} $\\pm$ 0.285 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.235 $\\pm$ 0.346 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 $\\pm$ 0.124 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_precision_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llX} \n',
        '\\toprule \n',
        'Prompt & \\gls{llm} & case_study1 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & - $\\pm$ - \\\\\n',
        ' & Qwen3 235b a22b & 0.578 $\\pm$ 0.148 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.987 $\\pm$ 0.458 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.988} $\\pm$ 0.224 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_accuracy_double_case_studies_overall() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt & \\gls{llm} & case_study1 & case_study2 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 $\\pm$ 0.012 & \\textbf{0.633} $\\pm$ 0.982 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} $\\pm$ 0.285 & 0.61 $\\pm$ 0.174 \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & 0.235 $\\pm$ 0.346 & 0.124 $\\pm$ 0.387 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 $\\pm$ 0.124 & 0.174 $\\pm$ 0.864 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.mark.parametrize('eval_tech,print_std_dev,rela,expected', [(Accuracy, True, 'overall', lf('expected_table_accuracy_overall')),
                                                                   (Precision, True, 'overall', lf('expected_table_precision_overall'))])
def test_create_case_studies_binary_classification_table_single_case_study(eval_results_folder_bin_class_case_studies, eval_tech, print_std_dev, rela, expected):
    create_case_studies_binary_classification_table(root_folders = [eval_results_folder_bin_class_case_studies / 'case_study1'], output_location = eval_results_folder_bin_class_case_studies / 'tmp_out.tex', eval_technique = eval_tech, print_std_dev=print_std_dev, relationship=rela, round_decimal=3)
    with open(eval_results_folder_bin_class_case_studies /  'tmp_out.tex', mode='r') as f:
        file_lines = f.readlines()
    assert expected == file_lines

@pytest.mark.parametrize('eval_tech,print_std_dev,rela,expected', [(Accuracy, True, 'overall', lf('expected_table_accuracy_double_case_studies_overall'))])
def test_create_case_studies_binary_classification_table_double_case_study(eval_results_folder_bin_class_case_studies, eval_tech, print_std_dev, rela, expected):
    create_case_studies_binary_classification_table(root_folders = [eval_results_folder_bin_class_case_studies / 'case_study1', eval_results_folder_bin_class_case_studies / 'case_study2'], output_location = eval_results_folder_bin_class_case_studies / 'tmp_out.tex', eval_technique = eval_tech, print_std_dev=print_std_dev, relationship=rela, round_decimal=3)
    with open(eval_results_folder_bin_class_case_studies /  'tmp_out.tex', mode='r') as f:
        file_lines = f.readlines()
    assert expected == file_lines

# consistency table fixtures
@pytest.fixture
def eval_results_consistency(dummy_model_source) -> list[EvalSerialization]:
    '''structure of EvalSerializations to save and load
    '''
    eval1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='ConditionalViolation', overall=0.0123, relationships={'symmetry': 0.4356, 'invers': 0.11111}), 
                              mean=EvalReport(eval_name='ConditionalViolation', overall=0.7758, relationships={'symmetry': 0.8888, 'invers': 0.5334}),
                              median=EvalReport(eval_name='ConditionalViolation', overall=0.8232, relationships={'within': 0.979, 'disjoint': 0.9648}),
                              pop=2, count_None=EvalReport(eval_name='ConditionalViolation', overall=0, relationships={'symmetry': 0, 'invers': 0}))
    eval2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='ConditionalViolation', overall=None, relationships={'symmetry': None, 'invers': None}), 
                              mean=EvalReport(eval_name='ConditionalViolation', overall=None, relationships={'symmetry': 0.2114, 'invers': 0.3121}),
                              median=EvalReport(eval_name='ConditionalViolation', overall=None, relationships={'within': 0.5687, 'disjoint': 0.2412}),
                              pop=2, count_None=EvalReport(eval_name='ConditionalViolation', overall=0, relationships={'symmetry': 0, 'invers': 0}))
    eval3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='ConditionalViolation', overall=0.234, relationships={'symmetry': 0.8457, 'invers': 0.0247}), 
                              mean=EvalReport(eval_name='ConditionalViolation', overall=0.487, relationships={'symmetry': 0.4457, 'invers': 0.3648}),
                              median=EvalReport(eval_name='ConditionalViolation', overall=0.6322, relationships={'within': 0.1288, 'disjoint': 0.1863}),
                              pop=2, count_None=EvalReport(eval_name='ConditionalViolation', overall=0, relationships={'symmetry': 0, 'invers': 0}))
    eval4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='ConditionalViolation', overall=0.2854, relationships={'symmetry': 0.2316, 'invers': 0.1458}), 
                              mean=EvalReport(eval_name='ConditionalViolation', overall=0.968, relationships={'symmetry': 0.6478, 'invers': 0.5214}),
                              median=EvalReport(eval_name='ConditionalViolation', overall=0.4222, relationships={'within': 0.4677, 'disjoint': 0.5333}),
                              pop=2, count_None=EvalReport(eval_name='ConditionalViolation', overall=0, relationships={'symmetry': 0, 'invers': 0}))
    return [eval1, eval2, eval3, eval4]

@pytest.fixture
def expected_table_consistency() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXXX} \n',
        '\\toprule \n',
        'Prompt & LLM & overall & invers & symmetry \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 $\\pm$ 0.012 (2) & 0.533 $\\pm$ 0.111 (2) & 0.889 $\\pm$ 0.436 (2) \\\\\n',
        ' & Qwen3 235b a22b & - $\\pm$ - (2) & \\textbf{0.312} $\\pm$ - (2) & \\textbf{0.211} $\\pm$ - (2) \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & \\textbf{0.487} $\\pm$ 0.234 (2) & 0.365 $\\pm$ 0.025 (2) & 0.446 $\\pm$ 0.846 (2) \\\\\n',
        ' & Qwen3 235b a22b & 0.968 $\\pm$ 0.285 (2) & 0.521 $\\pm$ 0.146 (2) & 0.648 $\\pm$ 0.232 (2) \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_consistency_no_std_dev() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXXX} \n',
        '\\toprule \n',
        'Prompt & LLM & overall & invers & symmetry \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 (2) & 0.533 (2) & 0.889 (2) \\\\\n',
        ' & Qwen3 235b a22b & - (2) & \\textbf{0.312} (2) & \\textbf{0.211} (2) \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & \\textbf{0.487} (2) & 0.365 (2) & 0.446 (2) \\\\\n',
        ' & Qwen3 235b a22b & 0.968 (2) & 0.521 (2) & 0.648 (2) \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_consistency_one_prompt() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXXX} \n',
        '\\toprule \n',
        'Prompt & LLM & overall & invers & symmetry \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & \\textbf{0.776} $\\pm$ 0.012 (2) & 0.533 $\\pm$ 0.111 (2) & 0.889 $\\pm$ 0.436 (2) \\\\\n',
        ' & Qwen3 235b a22b & - $\\pm$ - (2) & \\textbf{0.312} $\\pm$ - (2) & \\textbf{0.211} $\\pm$ - (2) \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_consistency_symmetry_constraint() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt & LLM & overall & symmetry \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 $\\pm$ 0.012 (2) & 0.889 $\\pm$ 0.436 (2) \\\\\n',
        ' & Qwen3 235b a22b & - $\\pm$ - (2) & \\textbf{0.211} $\\pm$ - (2) \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & \\textbf{0.487} $\\pm$ 0.234 (2) & 0.446 $\\pm$ 0.846 (2) \\\\\n',
        ' & Qwen3 235b a22b & 0.968 $\\pm$ 0.285 (2) & 0.648 $\\pm$ 0.232 (2) \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def expected_table_consistency_invers_constraint() -> list[str]:
    return [
        '\\begin{tabularx}{\\textwidth}{llXX} \n',
        '\\toprule \n',
        'Prompt & LLM & overall & invers \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt1} & Gpt 5-mini NT & 0.776 $\\pm$ 0.012 (2) & 0.533 $\\pm$ 0.111 (2) \\\\\n',
        ' & Qwen3 235b a22b & - $\\pm$ - (2) & \\textbf{0.312} $\\pm$ - (2) \\\\\\midrule\n',
        '\\multirow[t]{2}{2em}{prompt2} & Gpt 5-mini NT & \\textbf{0.487} $\\pm$ 0.234 (2) & 0.365 $\\pm$ 0.025 (2) \\\\\n',
        ' & Qwen3 235b a22b & 0.968 $\\pm$ 0.285 (2) & 0.521 $\\pm$ 0.146 (2) \\\\\n',
        '\\bottomrule\n',
        '\\end{tabularx}'
    ]

@pytest.fixture
def eval_results_folder_consistency(tmp_path, prompt_llm_names, eval_results_consistency) -> Path:
    '''saves needed eval results in needed path and returns it
    '''
    # creating folder structure
    create_folder_system(tmp_path, prompt_llm_names[0], prompt_llm_names[1])
    # saving eval serializations
    i=0
    for prompt_name in prompt_llm_names[0]:
        for llm_name in prompt_llm_names[1]:
            eval_results_consistency[i].save(str(tmp_path / 'evaluation' / 'consistency' / prompt_name / llm_name / (eval_results_consistency[i].eval_name + '_' + prompt_name + '_' + llm_name + '.json')))
            i +=1
    return tmp_path


# tests
@pytest.mark.parametrize('print_std_dev,prompts,constraints,expected', [(True, [], [], lf('expected_table_consistency')),
                                                            (False, [], [], lf('expected_table_consistency_no_std_dev')),
                                                            (True, ['prompt1Prompt'], [], lf('expected_table_consistency_one_prompt')),
                                                            (True, [], ['symmetry'], lf('expected_table_consistency_symmetry_constraint')),
                                                            (True, [], ['invers'], lf('expected_table_consistency_invers_constraint'))])
def test_create_consistency_table(eval_results_folder_consistency, print_std_dev, prompts, constraints, expected):
    create_consistency_table(root_folder = eval_results_folder_consistency,
                             output_location = eval_results_folder_consistency / 'tmp_out.tex',
                             print_std_dev=print_std_dev,
                             round_decimal=3,
                             prompts=prompts,
                             constraints=constraints)
    with open(eval_results_folder_consistency / 'tmp_out.tex', mode='r') as f:
        file_lines = f.readlines()
    assert expected == file_lines

def test_consistency_output_folder_exception(eval_results_folder_consistency):
    with pytest.raises(ValueError):
        create_consistency_table(root_folder = eval_results_folder_consistency, output_location = eval_results_folder_consistency / 'tmp_out')
