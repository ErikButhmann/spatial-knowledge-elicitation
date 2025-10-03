import pytest
from pytest_lazy_fixtures import lf

from src.evaluation.eval_data_types import EvalReport
from src.evaluation.graph_similarity import DeltaCon
from src.serialization.result_serialization import EvalSerialization, ModelSource, TripleListSerialization
from src.triple_structure.interfaces import AbstractTriple
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_list import TripleList
from src.utils.eval_utils import calc_statistics, calc_and_save_statistics, cross_compare, divide


###### divide #######################################

# tests
@pytest.mark.parametrize('numerator,denominator,expected', [(1,2,0.5),
                                                            (1,-2,-0.5),
                                                            (-1,2,-0.5),
                                                            (-1,-2,0.5),
                                                            (0,2,0.0),
                                                            (0,-2,0.0),
                                                            (0.5,2.5,0.2),
                                                            (0.5,-2.5,-0.2),
                                                            (-0.5,2.5,-0.2),
                                                            (-0.5,-2.5,0.2),
                                                            (0.0,2.5,0.0),
                                                            (0.0,-2.5,0.0),
                                                            (1,2.0,0.5),
                                                            (1,-2.0,-0.5),
                                                            (-1,2.0,-0.5),
                                                            (-1,-2.0,0.5),
                                                            (1.0,2,0.5),
                                                            (1.0,-2,-0.5),
                                                            (-1.0,2,-0.5),
                                                            (-1.0,-2,0.5),
                                                            (0,2.0,0.0),
                                                            (0,-2.0,0.0),
                                                            (0.0,2,0.0),
                                                            (0.0,-2,0.0),
                                                            (1,0,None),
                                                            (-1,0,None),
                                                            (0,0, None),
                                                            (0.5,0.0,None),
                                                            (-0.5,0.0,None),
                                                            (0.0,0.0, None)])
def test_divide(numerator, denominator, expected):
    assert divide(numerator, denominator) == pytest.approx(expected)

@pytest.mark.parametrize('numerator,denominator', [(None, None),
                                                   (None, 2),
                                                   (None, 2.0),
                                                   (2, None),
                                                   (2.0, None)])
def test_divide_exception(numerator, denominator):
    with pytest.raises(TypeError):
        divide(numerator, denominator)

###### calc_statistics #######################################

# fixtures
@pytest.fixture
def eval_report_list1() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=1, relationships={'within':1 , 'disjoint':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean1() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.75, relationships={'within':0.6 , 'disjoint':0.9})

@pytest.fixture
def expected_std1() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.3535533906, relationships={'within':0.5656854249 , 'disjoint':0.1414213562})

@pytest.fixture
def expected_median1() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.75, relationships={'within':0.6 , 'disjoint':0.9})

@pytest.fixture
def expected_none1() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':0 , 'disjoint':0})


@pytest.fixture
def eval_report_list2() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    return [eval_report1]

@pytest.fixture
def expected_mean2() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})

@pytest.fixture
def expected_std2() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.0, relationships={'within':0.0 , 'disjoint':0.0})

@pytest.fixture
def expected_median2() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})

@pytest.fixture
def expected_none2() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':0 , 'disjoint':0})


@pytest.fixture
def eval_report_list3() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean3() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})

@pytest.fixture
def expected_std3() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.0, relationships={'within':0.0 , 'disjoint':0.0})

@pytest.fixture
def expected_median3() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})

@pytest.fixture
def expected_none3() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':0 , 'disjoint':0})


@pytest.fixture
def eval_report_list4() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':None , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean4() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':None , 'disjoint':0.9})

@pytest.fixture
def expected_std4() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.0, relationships={'within':None , 'disjoint':0.1414213562})

@pytest.fixture
def expected_median4() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':None , 'disjoint':0.9})

@pytest.fixture
def expected_none4() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=1, relationships={'within':2 , 'disjoint':0})


@pytest.fixture
def eval_report_list5() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean5() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':0.9})

@pytest.fixture
def expected_std5() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':0.1414213562})

@pytest.fixture
def expected_median5() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':0.9})

@pytest.fixture
def expected_none5() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=2, relationships={'within':2 , 'disjoint':0})


@pytest.fixture
def eval_report_list6() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.9, relationships={'within':None , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=0.8, relationships={'within':0.7 , 'disjoint':1})
    eval_report3 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    return [eval_report1, eval_report2, eval_report3]

@pytest.fixture
def expected_mean6() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.73333333333333, relationships={'within':0.45 , 'disjoint':0.8666666666666})

@pytest.fixture
def expected_std6() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.2081665999, relationships={'within':0.3535533906 , 'disjoint':0.1154700538})

@pytest.fixture
def expected_median6() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.8, relationships={'within':0.45 , 'disjoint':0.8})

@pytest.fixture
def expected_none6() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':1 , 'disjoint':0})


@pytest.fixture
def eval_report_list7() -> list[EvalReport]:
    '''tests different relationships in input eval reports
    '''
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=0.3, relationships={'within':0.6 , 'crosses':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean7() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.4, relationships={'within':0.4 , 'disjoint':0.8, 'crosses':1})

@pytest.fixture
def expected_std7() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.1414213562, relationships={'within':.2828427125 , 'disjoint':0, 'crosses':0})

@pytest.fixture
def expected_median7() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.4, relationships={'within':0.4 , 'disjoint':0.8, 'crosses':1})

@pytest.fixture
def expected_none7() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':0 , 'disjoint':0, 'crosses':0})


@pytest.fixture
def eval_report_list8() -> list[EvalReport]:
    '''tests different relationships in input eval reports
    '''
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=0.3, relationships={'within':0.6 })
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean8() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.4, relationships={'within':0.4 , 'disjoint':0.8})

@pytest.fixture
def expected_std8() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.1414213562, relationships={'within':0.2828427125 , 'disjoint':0})

@pytest.fixture
def expected_median8() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.4, relationships={'within':0.4 , 'disjoint':0.8})

@pytest.fixture
def expected_none8() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':0 , 'disjoint':0})


@pytest.fixture
def eval_report_list_exception1() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Precision', overall=0.3, relationships={'within':0.6 , 'disjoint':1})
    return [eval_report1, eval_report2]


# tests
@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_mean1')),
                                            (lf('eval_report_list2'), lf('expected_mean2')),
                                            (lf('eval_report_list3'), lf('expected_mean3')),
                                            (lf('eval_report_list4'), lf('expected_mean4')),
                                            (lf('eval_report_list5'), lf('expected_mean5')),
                                            (lf('eval_report_list6'), lf('expected_mean6')),
                                            (lf('eval_report_list7'), lf('expected_mean7')),
                                            (lf('eval_report_list8'), lf('expected_mean8'))])
def test_calc_mean(input, expected):
    result = calc_statistics(input)
    assert result[0].overall == pytest.approx(expected.overall)
    assert result[0].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_std1')),
                                            (lf('eval_report_list2'), lf('expected_std2')),
                                            (lf('eval_report_list3'), lf('expected_std3')),
                                            (lf('eval_report_list4'), lf('expected_std4')),
                                            (lf('eval_report_list5'), lf('expected_std5')),
                                            (lf('eval_report_list6'), lf('expected_std6')),
                                            (lf('eval_report_list7'), lf('expected_std7')),
                                            (lf('eval_report_list8'), lf('expected_std8'))])
def test_calc_std(input, expected):
    result = calc_statistics(input)
    assert result[1].overall == pytest.approx(expected.overall)
    assert result[1].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_median1')),
                                            (lf('eval_report_list2'), lf('expected_median2')),
                                            (lf('eval_report_list3'), lf('expected_median3')),
                                            (lf('eval_report_list4'), lf('expected_median4')),
                                            (lf('eval_report_list5'), lf('expected_median5')),
                                            (lf('eval_report_list6'), lf('expected_median6')),
                                            (lf('eval_report_list7'), lf('expected_median7')),
                                            (lf('eval_report_list8'), lf('expected_median8'))])
def test_calc_median(input, expected):
    result = calc_statistics(input)
    assert result[2].overall == pytest.approx(expected.overall)
    assert result[2].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_none1')),
                                            (lf('eval_report_list2'), lf('expected_none2')),
                                            (lf('eval_report_list3'), lf('expected_none3')),
                                            (lf('eval_report_list4'), lf('expected_none4')),
                                            (lf('eval_report_list5'), lf('expected_none5')),
                                            (lf('eval_report_list6'), lf('expected_none6')),
                                            (lf('eval_report_list7'), lf('expected_none7')),
                                            (lf('eval_report_list8'), lf('expected_none8'))])
def test_calc_none_count(input, expected):
    result = calc_statistics(input)
    assert result[3].overall == pytest.approx(expected.overall)
    assert result[3].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input', [(lf('eval_report_list_exception1')), ([])])
def test_calc_statistics_exception(input):
    with pytest.raises(ValueError):
        calc_statistics(input)

##################################################################


###### calc_and_save_statistics #######################################

@pytest.fixture
def model_source1() -> ModelSource:
    return ModelSource(source_name='llm1', prompt_type='prompt1')

@pytest.fixture
def model_source2() -> ModelSource:
    return ModelSource(source_name='llm2', prompt_type='prompt2')

@pytest.mark.parametrize('eval_list,expected_mean,expected_std,expected_median,expected_none', [
    (lf('eval_report_list1'), lf('expected_mean1'), lf('expected_std1'), lf('expected_median1'), lf('expected_none1')),
    (lf('eval_report_list2'), lf('expected_mean2'), lf('expected_std2'), lf('expected_median2'), lf('expected_none2')),
    (lf('eval_report_list3'), lf('expected_mean3'), lf('expected_std3'), lf('expected_median3'), lf('expected_none3')),
    (lf('eval_report_list4'), lf('expected_mean4'), lf('expected_std4'), lf('expected_median4'), lf('expected_none4')),
    (lf('eval_report_list5'), lf('expected_mean5'), lf('expected_std5'), lf('expected_median5'), lf('expected_none5')),
    (lf('eval_report_list6'), lf('expected_mean6'), lf('expected_std6'), lf('expected_median6'), lf('expected_none6'))
])
def test_calc_and_save_statistics(eval_list, expected_mean, expected_std, expected_median, expected_none, model_source1, model_source2, tmp_path):
    comp_seria = EvalSerialization(model_source1=model_source1,
                             model_source2=model_source2,
                             std_dev=expected_std,
                             mean=expected_mean,
                             median=expected_median,
                             pop=len(eval_list),
                             count_None=expected_none)
    temp_file_name = 'tmp_file.json'
    calc_and_save_statistics(eval_reports=eval_list,
                   source_name1=model_source1.source_name,
                   prompt_type1=model_source1.prompt_type,
                   source_name2=model_source2.source_name,
                   prompt_type2=model_source2.prompt_type,
                   save_dir=tmp_path,
                   save_file_name=temp_file_name)

    loaded_serial = EvalSerialization.load(str(tmp_path / temp_file_name))

    assert loaded_serial.mean.overall == pytest.approx(comp_seria.mean.overall)
    assert loaded_serial.std_dev.overall == pytest.approx(comp_seria.std_dev.overall)
    assert loaded_serial.median.overall == pytest.approx(comp_seria.median.overall)
    assert loaded_serial.mean.relationships == pytest.approx(comp_seria.mean.relationships)
    assert loaded_serial.std_dev.relationships == pytest.approx(comp_seria.std_dev.relationships)
    assert loaded_serial.median.relationships == pytest.approx(comp_seria.median.relationships)
    assert loaded_serial.count_None == pytest.approx(comp_seria.count_None)
    assert loaded_serial.model_source1 == comp_seria.model_source1
    assert loaded_serial.model_source2 == comp_seria.model_source2
    assert loaded_serial.pop == comp_seria.pop
    assert loaded_serial.eval_name == comp_seria.eval_name

@pytest.mark.parametrize('file_ending', [(''), ('.txt')])
def test_calc_and_save_statistics_file_ending(file_ending, tmp_path, eval_report_list1, model_source1, model_source2, expected_mean1, expected_std1, expected_median1, expected_none1):
    comp_seria = EvalSerialization(model_source1=model_source1,
                             model_source2=model_source2,
                             std_dev=expected_std1,
                             mean=expected_mean1,
                             median=expected_median1,
                             pop=len(eval_report_list1),
                             count_None=expected_none1)

    temp_file_name = 'my_file_name' + file_ending

    calc_and_save_statistics(eval_reports=eval_report_list1,
                   source_name1=model_source1.source_name,
                   prompt_type1=model_source1.prompt_type,
                   source_name2=model_source2.source_name,
                   prompt_type2=model_source2.prompt_type,
                   save_dir=tmp_path,
                   save_file_name=temp_file_name)

    loaded_serial = EvalSerialization.load(str(tmp_path / 'my_file_name.json'))

    assert loaded_serial.mean.overall == pytest.approx(comp_seria.mean.overall)
    assert loaded_serial.std_dev.overall == pytest.approx(comp_seria.std_dev.overall)
    assert loaded_serial.mean.relationships == pytest.approx(comp_seria.mean.relationships)
    assert loaded_serial.std_dev.relationships == pytest.approx(comp_seria.std_dev.relationships)
    assert loaded_serial.count_None == pytest.approx(comp_seria.count_None)
    assert loaded_serial.model_source1 == comp_seria.model_source1
    assert loaded_serial.model_source2 == comp_seria.model_source2
    assert loaded_serial.pop == comp_seria.pop
    assert loaded_serial.eval_name == comp_seria.eval_name


##################################################################

###### cross_compare #######################################
# using DeltaCon distance as an example Evaluation metric
# we could test this for all possible metrics but these tests are also
# done in the unit tests of the respective metrics and here we especially
# focus on the correct resulting data structure

# fixtures
@pytest.fixture
def triple_list1() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='disjoint', object='B')
    triple2 = Triple(subject='B', predicate='disjoint', object='A')
    triple3 = Triple(subject='B', predicate='disjoint', object='C')
    triple4 = Triple(subject='A', predicate='within', object='C')
    triple5 = Triple(subject='C', predicate='within', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def triple_list2() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='within', object='B')
    triple2 = Triple(subject='B', predicate='within', object='A')
    triple3 = Triple(subject='C', predicate='within', object='B')
    triple4 = Triple(subject='A', predicate='within', object='C')
    triple5 = Triple(subject='A', predicate='disjoint', object='C')
    triple6 = Triple(subject='C', predicate='disjoint', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5, triple6])

@pytest.fixture
def triple_list3() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='disjoint', object='B')
    triple2 = Triple(subject='B', predicate='disjoint', object='A')
    triple3 = Triple(subject='B', predicate='disjoint', object='C')
    triple4 = Triple(subject='A', predicate='crosses', object='C')
    triple5 = Triple(subject='C', predicate='crosses', object='C')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def triple_list4() -> TripleList[Triple]:
    triple1 = Triple(subject='A', predicate='crosses', object='C')
    triple2 = Triple(subject='C', predicate='crosses', object='C')
    return TripleList[Triple](triples=[triple1, triple2])

@pytest.fixture
def triple_list1_bool() -> TripleList[BoolTriple]:
    '''same as triple_list1 but uses BoolTriples with some triples marked as false.
    Should provide same results as triple_list1 since false Triples are not counted.
    '''
    triple1 = BoolTriple(triple=Triple(subject='A', predicate='disjoint', object='B'), truthful=True)
    triple2 = BoolTriple(triple=Triple(subject='B', predicate='disjoint', object='A'), truthful=True)
    triple3 = BoolTriple(triple=Triple(subject='B', predicate='disjoint', object='C'), truthful=True)
    triple4 = BoolTriple(triple=Triple(subject='A', predicate='within', object='C'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='C', predicate='within', object='C'), truthful=True)
    triple6 = BoolTriple(triple=Triple(subject='C', predicate='within', object='B'), truthful=False)
    triple7 = BoolTriple(triple=Triple(subject='C', predicate='disjoint', object='B'), truthful=False)
    return TripleList[BoolTriple](triples=[triple1, triple2, triple3, triple4, triple5, triple6, triple7])

@pytest.fixture
def triple_list2_bool() -> TripleList[BoolTriple]:
    '''same as triple_list2 but uses BoolTriples with some triples marked as false.
    Should provide same results as triple_list2 since false Triples are not counted.
    '''
    triple1 = BoolTriple(triple=Triple(subject='A', predicate='within', object='B'), truthful=True)
    triple2 = BoolTriple(triple=Triple(subject='B', predicate='within', object='A'), truthful=True)
    triple3 = BoolTriple(triple=Triple(subject='C', predicate='within', object='B'), truthful=True)
    triple4 = BoolTriple(triple=Triple(subject='A', predicate='within', object='C'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='A', predicate='disjoint', object='C'), truthful=True)
    triple6 = BoolTriple(triple=Triple(subject='C', predicate='disjoint', object='C'), truthful=True)
    triple7 = BoolTriple(triple=Triple(subject='B', predicate='within', object='B'), truthful=False)
    triple8 = BoolTriple(triple=Triple(subject='C', predicate='disjoint', object='B'), truthful=False)
    return TripleList[BoolTriple](triples=[triple1, triple2, triple3, triple4, triple5, triple6, triple7, triple8])

@pytest.fixture
def elicitation_results1(triple_list1, triple_list2, triple_list3, triple_list4) -> dict[str, list[TripleListSerialization[Triple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list1),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list2)],
            'listB': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list4)]}

@pytest.fixture
def expected_eval_result1() -> dict[str, list[EvalReport]]:
    eval_name = 'DeltaCon'
    return {'listA_listA':[EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134})],
            'listA_listB':[EvalReport(eval_name=eval_name, overall=0.8280592374, relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.5443167563, relationships={'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017})],
            'listB_listB':[EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})]}

@pytest.fixture
def elicitation_results2(triple_list1, triple_list2, triple_list3, triple_list4) -> dict[str, list[TripleListSerialization[Triple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list1),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list2)],
            'listB': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list4)],
            'listC': [TripleListSerialization[Triple](model_source=model_source,model_triples=triple_list2),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3)]}

@pytest.fixture
def expected_eval_result2() -> dict[str, list[EvalReport]]:
    eval_name = 'DeltaCon'
    return {'listA_listA': [EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134})],
            'listA_listB': [
                            EvalReport(eval_name=eval_name, overall=0.8280592374, relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.5443167563, relationships={'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017})],
            'listA_listC': [
                            EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134}), 
                            EvalReport(eval_name=eval_name, overall=0.8280592374,relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}), 
                            EvalReport(eval_name=eval_name, overall=1, relationships={'within': 1, 'disjoint': 1}),
                            EvalReport(eval_name=eval_name, overall=0.4952477317,relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017})],
            'listB_listB': [EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})],
            'listB_listC': [
                            EvalReport(eval_name=eval_name, overall=0.4952477317,relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=1, relationships={'disjoint': 1, 'crosses': 1}),
                            EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})],
            'listC_listC': [EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017})]}

@pytest.fixture
def elicitation_results3(triple_list1, triple_list2, triple_list3) -> dict[str, list[TripleListSerialization[Triple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list1),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list2)],
            'listB': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3)]}

@pytest.fixture
def expected_eval_result3() -> dict[str, list[EvalReport]]:
    eval_name = 'DeltaCon'
    return {'listA_listA': [EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134})],
            'listA_listB': [EvalReport(eval_name=eval_name, overall=0.8280592374, relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017})],
            'listB_listB': []}

@pytest.fixture
def elicitation_results4(triple_list1_bool, triple_list2_bool, triple_list3, triple_list4) -> dict[str, list[TripleListSerialization[AbstractTriple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[BoolTriple](model_source=model_source, model_triples=triple_list1_bool), # type: ignore
                      TripleListSerialization[BoolTriple](model_source=model_source, model_triples=triple_list2_bool)],  # type: ignore
            'listB': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3),  # type: ignore
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list4)]} # type: ignore

@pytest.fixture
def expected_eval_result4() -> dict[str, list[EvalReport]]:
    eval_name = 'DeltaCon'
    return {'listA_listA': [EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134})],
            'listA_listB': [EvalReport(eval_name=eval_name, overall=0.8280592374, relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.5443167563, relationships={'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017})],
            'listB_listB':[EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})]}

@pytest.fixture
def elicitation_results5(triple_list1_bool, triple_list2_bool, triple_list3, triple_list4) -> dict[str, list[TripleListSerialization[AbstractTriple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[BoolTriple](model_source=model_source, model_triples=triple_list1_bool),  # type: ignore
                      TripleListSerialization[BoolTriple](model_source=model_source, model_triples=triple_list2_bool)],  # type: ignore
            'listB': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3),  # type: ignore
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list4)],  # type: ignore
            'listC': [TripleListSerialization[BoolTriple](model_source=model_source,model_triples=triple_list2_bool),  # type: ignore
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3)]} # type: ignore

@pytest.fixture
def expected_eval_result5() -> dict[str, list[EvalReport]]:
    eval_name = 'DeltaCon'
    return {'listA_listA': [EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134})],
            'listA_listB': [
                            EvalReport(eval_name=eval_name, overall=0.8280592374, relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.5443167563, relationships={'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017})],
            'listA_listC': [
                            EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134}), 
                            EvalReport(eval_name=eval_name, overall=0.8280592374,relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}), 
                            EvalReport(eval_name=eval_name, overall=1, relationships={'within': 1, 'disjoint': 1}),
                            EvalReport(eval_name=eval_name, overall=0.4952477317,relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017})],
            'listB_listB':[EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})],
            'listB_listC': [
                            EvalReport(eval_name=eval_name, overall=0.4952477317,relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=1, relationships={'disjoint': 1, 'crosses': 1}),
                            EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017}),
                            EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})],
            'listC_listC': [EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017})]}

@pytest.fixture
def elicitation_results6(triple_list1, triple_list2, triple_list3, triple_list4) -> dict[str, list[TripleListSerialization[Triple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list1),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list2),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list3),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list4)]}

@pytest.fixture
def expected_eval_result6() -> dict[str, list[EvalReport]]:
    eval_name = 'DeltaCon'
    return {'listA_listA':[EvalReport(eval_name=eval_name, overall=0.4855776295, relationships={'within': 0.4790703096, 'disjoint': 0.4933864134}),
                           EvalReport(eval_name=eval_name, overall=0.8280592374, relationships={'within': 0.570148017, 'disjoint': 1, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.5443167563, relationships={'within': 0.570148017, 'disjoint': 0.5098750753, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.4952477317, relationships={'within': 0.460124237, 'disjoint': 0.4933864134, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.515136127, relationships={'within': 0.460124237, 'disjoint': 0.570148017, 'crosses': 0.570148017}),
                           EvalReport(eval_name=eval_name, overall=0.7899464608, relationships={'crosses': 1, 'disjoint': 0.5098750753})]}

@pytest.fixture
def elicitation_results_exception1() -> dict[str, list[TripleListSerialization[Triple]]]:
    return {}

@pytest.fixture
def elicitation_results_exception2(triple_list1, triple_list2) -> dict[str, list[TripleListSerialization[Triple]]]:
    model_source = ModelSource(source_name='my_llm', prompt_type='my_prompt')
    return {'listA': [TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list1),
                      TripleListSerialization[Triple](model_source=model_source, model_triples=triple_list2)],
            'listB': []}

# tests
@pytest.mark.parametrize('input,expected', [
                        (lf('elicitation_results1'), lf('expected_eval_result1')),
                        (lf('elicitation_results2'), lf('expected_eval_result2')),
                        (lf('elicitation_results3'), lf('expected_eval_result3')),
                        (lf('elicitation_results4'), lf('expected_eval_result4')),
                        (lf('elicitation_results5'), lf('expected_eval_result5')),
                        (lf('elicitation_results6'), lf('expected_eval_result6'))
                        ])
def test_cross_compare_keys(input, expected):
    my_deltacon = DeltaCon()
    compare_result = cross_compare(input, my_deltacon)

    assert compare_result.keys() == expected.keys()

@pytest.mark.parametrize('input,expected', [
                        (lf('elicitation_results1'), lf('expected_eval_result1')),
                        (lf('elicitation_results2'), lf('expected_eval_result2')),
                        (lf('elicitation_results3'), lf('expected_eval_result3')),
                        (lf('elicitation_results4'), lf('expected_eval_result4')),
                        (lf('elicitation_results5'), lf('expected_eval_result5')),
                        (lf('elicitation_results6'), lf('expected_eval_result6'))
                        ])
def test_cross_compare_list_length(input, expected):
    my_deltacon = DeltaCon()
    compare_result = cross_compare(input, my_deltacon)

    for key, eval_list in compare_result.items():
        assert len(eval_list) == len(expected[key])

@pytest.mark.parametrize('input,expected', [
                        (lf('elicitation_results1'), lf('expected_eval_result1')),
                        (lf('elicitation_results2'), lf('expected_eval_result2')),
                        (lf('elicitation_results3'), lf('expected_eval_result3')),
                        (lf('elicitation_results4'), lf('expected_eval_result4')),
                        (lf('elicitation_results5'), lf('expected_eval_result5')),
                        (lf('elicitation_results6'), lf('expected_eval_result6'))
                        ])
def test_cross_compare_overall(input, expected):
    my_deltacon = DeltaCon()
    compare_result = cross_compare(input, my_deltacon)

    for key, eval_list in compare_result.items():
        for i in range(len(eval_list)):
            assert eval_list[i].overall == pytest.approx(expected[key][i].overall)

@pytest.mark.parametrize('input,expected', [
                        (lf('elicitation_results1'), lf('expected_eval_result1')),
                        (lf('elicitation_results2'), lf('expected_eval_result2')),
                        (lf('elicitation_results3'), lf('expected_eval_result3')),
                        (lf('elicitation_results4'), lf('expected_eval_result4')),
                        (lf('elicitation_results5'), lf('expected_eval_result5')),
                        (lf('elicitation_results6'), lf('expected_eval_result6'))
                        ])
def test_cross_compare_relationships(input, expected):
    my_deltacon = DeltaCon()
    compare_result = cross_compare(input, my_deltacon)

    for key, eval_list in compare_result.items():
        for i in range(len(eval_list)):
            assert eval_list[i].relationships == pytest.approx(expected[key][i].relationships)

@pytest.mark.parametrize('input', [
                        (lf('elicitation_results_exception1')), 
                        (lf('elicitation_results_exception2'))])
def test_cross_compare_exception(input):
    my_deltacon = DeltaCon()
    with pytest.raises(ValueError):
        compare_results = cross_compare(input, my_deltacon)
