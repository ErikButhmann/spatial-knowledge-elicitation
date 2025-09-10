import pytest
from pytest_lazy_fixtures import lf

from pathlib import Path

from src.evaluation.eval_data_types import EvalReport
from src.evaluation.statistics import Accuracy, FalsePositiveRate, Precision
from src.serialization.result_serialization import EvalSerialization, ModelSource
from src.utils.tables import create_rq1_table
from src.utils.folder_system import create_folder_system

# fixtures
@pytest.fixture
def prompt_llm_names() -> tuple[list[str], list[str]]:
    # prompts have strange names because create_rq1_table omits trailing characters to avoid
    # long prompt names (original prompts have names like BoolPrompt or ClozePrompt)
    return (['prompt1Prompt', 'prompt2Prompt'], ['gpt-5-mini-nt', 'qwen3-235b-a22b'])

@pytest.fixture
def dummy_model_source() -> ModelSource:
    '''dummy model source without meaningful entries (not needed for these tests)
    '''
    return ModelSource(source_name='', prompt_type='')

@pytest.fixture
def eval_results(dummy_model_source) -> list[EvalSerialization]:
    '''structure of EvalSerializations to save and load
    '''
    eval_acc_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.0123, relationships={'within': 0.4356, 'disjoint': 0.11111}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.7758, relationships={'within': 0.8888, 'disjoint': 0.5334}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=None, relationships={'within': None, 'disjoint': None}), 
                              mean=EvalReport(eval_name='Precision', overall=None, relationships={'within': 0.2114, 'disjoint': 0.3121}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_1 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.234, relationships={'within': 0.8457, 'disjoint': 0.0247}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.487, relationships={'within': 0.4457, 'disjoint': 0.3648}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.2854, relationships={'within': 0.2315, 'disjoint': 0.1458}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.968, relationships={'within': 0.6478, 'disjoint': 0.5214}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=0.148, relationships={'within': 0.1234, 'disjoint': 0.0897}), 
                              mean=EvalReport(eval_name='Precision', overall=0.5784, relationships={'within': 0.2345, 'disjoint': 0.9878}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_2 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.1258, relationships={'within': 0.1234, 'disjoint': 0.0124}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.7841, relationships={'within': 0.01237, 'disjoint': 0.3478}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.3458, relationships={'within': 0.5427, 'disjoint': 0.0213}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.2354, relationships={'within': 0.7854, 'disjoint': 0.25}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=0.458, relationships={'within': 0.5687, 'disjoint': 0.9687}), 
                              mean=EvalReport(eval_name='Precision', overall=0.9874, relationships={'within': 0.8974, 'disjoint': 0.9684}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_3 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.6874, relationships={'within': 0.3254, 'disjoint': 0.00234}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.05784, relationships={'within': 0.08964, 'disjoint': 0.85}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_acc_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Accuracy', overall=0.12384, relationships={'within': 0.7854, 'disjoint': 0.1254}), 
                              mean=EvalReport(eval_name='Accuracy', overall=0.7686, relationships={'within': 0.4327, 'disjoint': 0.86964}),
                              pop=2, count_None=EvalReport(eval_name='Accuracy', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_prec_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='Precision', overall=0.2238, relationships={'within': 0.0124, 'disjoint': 0.1529}), 
                              mean=EvalReport(eval_name='Precision', overall=0.9877, relationships={'within': 0.4568, 'disjoint': 0.8769}),
                              pop=2, count_None=EvalReport(eval_name='Precision', overall=0, relationships={'within': 0, 'disjoint': 0}))
    eval_fpr_4 = EvalSerialization(model_source1=dummy_model_source, model_source2=dummy_model_source,
                              std_dev=EvalReport(eval_name='FalsePositiveRate', overall=0.02547, relationships={'within': 0.698, 'disjoint': 0.1457}), 
                              mean=EvalReport(eval_name='FalsePositiveRate', overall=0.7849, relationships={'within': 0.0355, 'disjoint': 0.01489}),
                              pop=2, count_None=EvalReport(eval_name='FalsePositiveRate', overall=0, relationships={'within': 0, 'disjoint': 0}))
    return [eval_acc_1, eval_prec_1, eval_fpr_1, eval_acc_2, eval_prec_2, eval_fpr_2, eval_acc_3, eval_prec_3, eval_fpr_3, eval_acc_4, eval_prec_4, eval_fpr_4]

@pytest.fixture
def expected_table_accuracy_mean_overall() -> list[str]:
    return [
        '\\begin{tabular}{lll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & 0.776 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & 0.235 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def expected_table_accuracy_precision_mean_overall() -> list[str]:
    return [
        '\\begin{tabular}{llll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy & Precision \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & 0.776 & None \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.968} & 0.578 \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & 0.235 & 0.987 \\\\\n',
        ' & Qwen3 235b a22b & 0.769 & \\textbf{0.988} \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def expected_table_accuracy_precision_stdev_overall() -> list[str]:
    return [
        '\\begin{tabular}{llll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy & Precision \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & \\textbf{0.012} & None \\\\\n',
        ' & Qwen3 235b a22b & 0.285 & \\textbf{0.148} \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & 0.346 & 0.458 \\\\\n',
        ' & Qwen3 235b a22b & 0.124 & 0.224 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def expected_table_accuracy_mean_within() -> list[str]:
    return [
        '\\begin{tabular}{lll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & \\textbf{0.889} \\\\\n',
        ' & Qwen3 235b a22b & 0.648 \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & 0.785 \\\\\n',
        ' & Qwen3 235b a22b & 0.433 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def expected_table_accuracy_precision_mean_disjoint() -> list[str]:
    return [
        '\\begin{tabular}{llll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & Accuracy & Precision \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & 0.533 & 0.312 \\\\\n',
        ' & Qwen3 235b a22b & 0.521 & \\textbf{0.988} \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & 0.25 & 0.968 \\\\\n',
        ' & Qwen3 235b a22b & \\textbf{0.87} & 0.877 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def expected_table_fpr_mean_overall() -> list[str]:
    return [
        '\\begin{tabular}{lll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & \\gls{fpr} \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & 0.487 \\\\\n',
        ' & Qwen3 235b a22b & 0.784 \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & \\textbf{0.058} \\\\\n',
        ' & Qwen3 235b a22b & 0.785 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def expected_table_fpr_accuracy_mean_overall() -> list[str]:
    return [
        '\\begin{tabular}{llll} \n',
        '\\toprule \n',
        'Prompt Type & \\gls{llm} & \\gls{fpr} & Accuracy \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt1} & Gpt 5-mini NT & 0.487 & 0.776 \\\\\n',
        ' & Qwen3 235b a22b & 0.784 & \\textbf{0.968} \\\\\\midrule\n',
        '\\multirow[t]{2}{4em}{prompt2} & Gpt 5-mini NT & \\textbf{0.058} & 0.235 \\\\\n',
        ' & Qwen3 235b a22b & 0.785 & 0.769 \\\\\n',
        '\\bottomrule\n',
        '\\end{tabular}'
    ]

@pytest.fixture
def eval_results_folder(tmp_path, prompt_llm_names, eval_results) -> Path:
    '''saves needed eval results in needed path and returns it
    '''
    # creating folder structure
    create_folder_system(tmp_path, prompt_llm_names[0], prompt_llm_names[1])
    # saving eval serializations
    i=0
    for prompt_name in prompt_llm_names[0]:
        for llm_name in prompt_llm_names[1]:
            for _ in range(3):
                eval_results[i].save(str(tmp_path / 'evaluation' / 'rq1' / prompt_name / llm_name / (eval_results[i].eval_name + '_' + prompt_name + '_' + llm_name + '.json')))
                i +=1
    return tmp_path


# tests
@pytest.mark.parametrize('eval_tech,stat_meas,rela,expected', [([Accuracy], 'mean', 'overall', lf('expected_table_accuracy_mean_overall')),
                                                               ([Accuracy, Precision], 'mean', 'overall', lf('expected_table_accuracy_precision_mean_overall')),
                                                               ([Accuracy, Precision], 'std_dev', 'overall', lf('expected_table_accuracy_precision_stdev_overall')),
                                                               ([Accuracy], 'mean', 'within', lf('expected_table_accuracy_mean_within')),
                                                               ([Accuracy, Precision], 'mean', 'disjoint', lf('expected_table_accuracy_precision_mean_disjoint')),
                                                               ([FalsePositiveRate], 'mean', 'overall', lf('expected_table_fpr_mean_overall')),
                                                               ([FalsePositiveRate, Accuracy], 'mean', 'overall', lf('expected_table_fpr_accuracy_mean_overall'))])
def test_create_rq1_table(eval_results_folder, eval_tech, stat_meas, rela, expected):
    create_rq1_table(root_folder = eval_results_folder, output_location = eval_results_folder / 'tmp_out.tex', eval_techniques = eval_tech, statistical_measure=stat_meas, relationship=rela)
    with open(eval_results_folder / 'tmp_out.tex', mode='r') as f:
        file_lines = f.readlines()
    assert expected == file_lines

def test_output_folder_exception(eval_results_folder):
    with pytest.raises(ValueError):
        create_rq1_table(root_folder = eval_results_folder, output_location = eval_results_folder / 'tmp_out', eval_techniques = [Accuracy], statistical_measure='mean', relationship='overall')

def test_statistical_measure_exception(eval_results_folder):
    with pytest.raises(AttributeError):
        create_rq1_table(root_folder = eval_results_folder, output_location = eval_results_folder / 'tmp_out.tex', eval_techniques = [Accuracy], statistical_measure='something_wrong', relationship='overall')

def test_relationship_exception(eval_results_folder):
    with pytest.raises(KeyError):
        create_rq1_table(root_folder = eval_results_folder, output_location = eval_results_folder / 'tmp_out.tex', eval_techniques = [Accuracy], statistical_measure='mean', relationship='something_wrong')