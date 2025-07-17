import pytest
from pytest_lazy_fixtures import lf

from src.evaluation.eval_report import EvalReport
from src.utils.eval_utils import calc_mean_and_stdev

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
def expected_none6() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0, relationships={'within':1 , 'disjoint':0})


@pytest.fixture
def eval_report_list_exception1() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Precision', overall=0.3, relationships={'within':0.6 , 'disjoint':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def eval_report_list_exception2() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=0.3, relationships={'within':0.6 , 'crosses':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def eval_report_list_exception3() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':0.2 , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=0.3, relationships={'within':0.6 })
    return [eval_report1, eval_report2]


# tests
@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_mean1')),
                                            (lf('eval_report_list2'), lf('expected_mean2')),
                                            (lf('eval_report_list3'), lf('expected_mean3')),
                                            (lf('eval_report_list4'), lf('expected_mean4')),
                                            (lf('eval_report_list5'), lf('expected_mean5')),
                                            (lf('eval_report_list6'), lf('expected_mean6'))])
def test_calc_mean(input, expected):
    result = calc_mean_and_stdev(input)
    assert result[0].overall == pytest.approx(expected.overall)
    assert result[0].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_std1')),
                                            (lf('eval_report_list2'), lf('expected_std2')),
                                            (lf('eval_report_list3'), lf('expected_std3')),
                                            (lf('eval_report_list4'), lf('expected_std4')),
                                            (lf('eval_report_list5'), lf('expected_std5')),
                                            (lf('eval_report_list6'), lf('expected_std6'))])
def test_calc_std(input, expected):
    result = calc_mean_and_stdev(input)
    assert result[1].overall == pytest.approx(expected.overall)
    assert result[1].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_none1')),
                                            (lf('eval_report_list2'), lf('expected_none2')),
                                            (lf('eval_report_list3'), lf('expected_none3')),
                                            (lf('eval_report_list4'), lf('expected_none4')),
                                            (lf('eval_report_list5'), lf('expected_none5')),
                                            (lf('eval_report_list6'), lf('expected_none6'))])
def test_calc_none_count(input, expected):
    result = calc_mean_and_stdev(input)
    assert result[2].overall == pytest.approx(expected.overall)
    assert result[2].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input', [(lf('eval_report_list_exception1')), (lf('eval_report_list_exception2')), ([]), (lf('eval_report_list_exception3'))])
def test_calc_mean_and_stdev_exception(input):
    with pytest.raises(ValueError):
        calc_mean_and_stdev(input)