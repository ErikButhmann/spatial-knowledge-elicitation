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
    return EvalReport(eval_name='Accuracy', overall=0.25, relationships={'within':0.4 , 'disjoint':0.1})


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
def eval_report_list4() -> list[EvalReport]:
    eval_report1 = EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':None , 'disjoint':0.8})
    eval_report2 = EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':1})
    return [eval_report1, eval_report2]

@pytest.fixture
def expected_mean4() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.5, relationships={'within':None , 'disjoint':0.9})

@pytest.fixture
def expected_std4() -> EvalReport:
    return EvalReport(eval_name='Accuracy', overall=0.0, relationships={'within':None , 'disjoint':0.1})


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
    return EvalReport(eval_name='Accuracy', overall=None, relationships={'within':None , 'disjoint':0.1})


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


# tests
@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_mean1')),
                                            (lf('eval_report_list2'), lf('expected_mean2')),
                                            (lf('eval_report_list3'), lf('expected_mean3')),
                                            (lf('eval_report_list4'), lf('expected_mean4')),
                                            (lf('eval_report_list5'), lf('expected_mean5'))])
def test_calc_mean(input, expected):
    result = calc_mean_and_stdev(input)
    assert result[0].overall == pytest.approx(expected.overall)
    assert result[0].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input,expected', [(lf('eval_report_list1'), lf('expected_std1')),
                                            (lf('eval_report_list2'), lf('expected_std2')),
                                            (lf('eval_report_list3'), lf('expected_std3')),
                                            (lf('eval_report_list4'), lf('expected_std4')),
                                            (lf('eval_report_list5'), lf('expected_std5'))])
def test_calc_std(input, expected):
    result = calc_mean_and_stdev(input)
    assert result[1].overall == pytest.approx(expected.overall)
    assert result[1].relationships == pytest.approx(expected.relationships)

@pytest.mark.parametrize('input', [(lf('eval_report_list_exception1')), (lf('eval_report_list_exception2')), ([])])
def test_calc_mean_and_stdev_exception(input):
    with pytest.raises(ValueError):
        calc_mean_and_stdev(input)