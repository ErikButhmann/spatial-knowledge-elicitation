import pytest
from pytest_lazy_fixtures import lf

from src.evaluation.eval_data_types import EvalReport, CountDict
from src.evaluation.statistics import Statistics, Accuracy
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_list import TripleList

# fixtures
@pytest.fixture
def true_triple_list() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def input_triple_list1() -> TripleList[Triple]:
    '''tests same models, i.e. no FP or FN.
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def expected_triple_list1() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=1, relationships={'within':1 , 'disjoint':1})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list2() -> TripleList[Triple]:
    '''tests slightly changed models.
    '''
    triple1 = Triple(subject='Germany', predicate='within', object='Dresden')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def expected_triple_list2() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':16, 'relationships': {'within':7 , 'disjoint':9}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=16/18, relationships={'within':7/9 , 'disjoint':1})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list3() -> TripleList[Triple]:
    '''tests slightly changed model with one triple more.
    '''
    triple1 = Triple(subject='Germany', predicate='within', object='Dresden')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='within', object='Germany')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list3() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':17, 'relationships': {'within':8 , 'disjoint':9}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=17/18, relationships={'within':8/9 , 'disjoint':1})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list4() -> TripleList[Triple]:
    '''tests TripleList with only one triple thats true.
    '''
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    return TripleList[Triple](triples=[triple2])

@pytest.fixture
def expected_triple_list4() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':16, 'relationships': {'within':8 , 'disjoint':8}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=16/18, relationships={'within':8/9 , 'disjoint':8/9})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list5() -> TripleList[Triple]:
    '''tests TripleList with only one triple thats false.
    '''
    triple2 = Triple(subject='Germany', predicate='within', object='Berlin')
    return TripleList[Triple](triples=[triple2])

@pytest.fixture
def expected_triple_list5() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':14, 'relationships': {'within':6 , 'disjoint':8}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=14/18, relationships={'within':6/9 , 'disjoint':8/9})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list6() -> TripleList[Triple]:
    '''tests completely false model
    '''
    triple1 = Triple(subject='Germany', predicate='within', object='Dresden')
    triple2 = Triple(subject='Germany', predicate='within', object='Berlin')
    triple3 = Triple(subject='Germany', predicate='disjoint', object='Germany')
    triple4 = Triple(subject='Dresden', predicate='disjoint', object='Dresden')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list6() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':11, 'relationships': {'within':5 , 'disjoint':6}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=11/18, relationships={'within':5/9 , 'disjoint':6/9})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list7() -> TripleList[Triple]:
    '''model with additional entity
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='disjoint', object='Bremen')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list7() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':19, 'relationships': {'within':9 , 'disjoint':10}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/19, relationships={'within':1 , 'disjoint':9/10})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list8() -> TripleList[Triple]:
    '''model with additional relationship
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='crosses', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list8() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':19, 'relationships': {'within':9 , 'disjoint':9, 'crosses':1}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/19, relationships={'within':1 , 'disjoint':1, 'crosses':0})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list9() -> TripleList[BoolTriple]:
    '''testing behaviour if there are false Triples. The resulting true triple list is equal to input_triple_list3
    and should have the same results since we only compare true triples
    '''
    triple1 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Dresden'), truthful=True)
    triple2 = BoolTriple(triple=Triple(subject='Berlin', predicate='within', object='Germany'), truthful=True)
    triple3 = BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Berlin'), truthful=True)
    triple4 = BoolTriple(triple=Triple(subject='Dresden', predicate='within', object='Germany'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Berlin'), truthful=False)
    triple6 = BoolTriple(triple=Triple(subject='Berlin', predicate='disjoint', object='Germany'), truthful=False)
    return TripleList[BoolTriple](triples=[triple1, triple2, triple3, triple4, triple5, triple6])

@pytest.fixture
def expected_triple_list9() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':17, 'relationships': {'within':8 , 'disjoint':9}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=17/18, relationships={'within':8/9 , 'disjoint':1})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list10() -> TripleList[BoolTriple]:
    '''testing behaviour if there are false Triples. The resulting true triple list is equal to input_triple_list4
    and should have the same results since we only compare true triples
    '''
    triple2 = BoolTriple(triple=Triple(subject='Berlin', predicate='within', object='Germany'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Berlin'), truthful=False)
    triple6 = BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Germany'), truthful=False)
    return TripleList[BoolTriple](triples=[triple2, triple5, triple6])

@pytest.fixture
def expected_triple_list10() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':16, 'relationships': {'within':8 , 'disjoint':8}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=16/18, relationships={'within':8/9 , 'disjoint':8/9})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list11() -> TripleList[BoolTriple]:
    '''testing behaviour if there are false Triples. The resulting true triple list is equal to input_triple_list5
    and should have the same results since we only compare true triples
    '''
    triple2 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Berlin'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='Dresden', predicate='within', object='Berlin'), truthful=False)
    triple6 = BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Germany'), truthful=False)
    return TripleList[BoolTriple](triples=[triple2, triple5, triple6])

@pytest.fixture
def expected_triple_list11() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':14, 'relationships': {'within':6 , 'disjoint':8}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=14/18, relationships={'within':6/9 , 'disjoint':8/9})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list12() -> TripleList[Triple]:
    '''model with additional entity and additional relation
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='contains', object='Bremen')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list12() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':19, 'relationships': {'within':9 , 'disjoint':9, 'contains': 1}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/19, relationships={'within':1 , 'disjoint':1, 'contains':0})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list13() -> TripleList[Triple]:
    '''model with additional entity and additional relation in different configuration
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='within', object='Bremen')
    triple5 = Triple(subject='Dresden', predicate='contains', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def expected_triple_list13() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':20, 'relationships': {'within':10 , 'disjoint':9, 'contains': 1}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/20, relationships={'within':9/10 , 'disjoint':1, 'contains':0})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list14() -> TripleList[Triple]:
    '''model with additional entity and additional relation and no other triples
    '''
    triple4 = Triple(subject='Dresden', predicate='within', object='Bremen')
    triple5 = Triple(subject='Dresden', predicate='contains', object='Berlin')
    triple6 = Triple(subject='Hamburg', predicate='within', object='Dresden')
    return TripleList[Triple](triples=[triple4, triple5, triple6])

@pytest.fixture
def expected_triple_list14() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':15, 'relationships': {'within':7 , 'disjoint':8}}
    denominator: CountDict = {'overall':21, 'relationships': {'within':11 , 'disjoint':9, 'contains': 1}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=15/21, relationships={'within':7/11 , 'disjoint':8/9, 'contains':0})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list15() -> TripleList[Triple]:
    '''model with additional entity as a subject
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Bremen', predicate='within', object='Dresden')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list15() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':19, 'relationships': {'within':10 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/19, relationships={'within':9/10 , 'disjoint':1})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list16() -> TripleList[Triple]:
    '''model with additional entity as a subject and additional relation
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Bremen', predicate='contains', object='Dresden')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list16() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':19, 'relationships': {'within':9 , 'disjoint':9, 'contains': 1}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/19, relationships={'within':1 , 'disjoint':1, 'contains':0})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list17() -> TripleList[Triple]:
    '''model with two triples of an additional relation
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='contains', object='Dresden')
    triple5 = Triple(subject='Dresden', predicate='contains', object='Germany')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4, triple5])

@pytest.fixture
def expected_triple_list17() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    denominator: CountDict = {'overall':20, 'relationships': {'within':9 , 'disjoint':9, 'contains': 2}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=18/20, relationships={'within':1 , 'disjoint':1, 'contains':0})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

@pytest.fixture
def input_triple_list18() -> TripleList[Triple]:
    '''completely empty triple list
    '''
    return TripleList[Triple](triples=[])

@pytest.fixture
def expected_triple_list18() -> dict[str,CountDict|EvalReport]:
    numerator: CountDict = {'overall':15, 'relationships': {'within':7 , 'disjoint':8}}
    denominator: CountDict = {'overall':18, 'relationships': {'within':9 , 'disjoint':9}}
    accuracy: EvalReport = EvalReport(eval_name='Accuracy', overall=15/18, relationships={'within':7/9 , 'disjoint':8/9})
    return {'numerator': numerator, 'denominator':denominator, 'accuracy':accuracy}

# tests
@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7')),
                                           (lf('input_triple_list8'), lf('expected_triple_list8')),
                                           (lf('input_triple_list9'), lf('expected_triple_list9')),
                                           (lf('input_triple_list10'), lf('expected_triple_list10')),
                                           (lf('input_triple_list11'), lf('expected_triple_list11')),
                                           (lf('input_triple_list12'), lf('expected_triple_list12')),
                                           (lf('input_triple_list13'), lf('expected_triple_list13')),
                                           (lf('input_triple_list14'), lf('expected_triple_list14')),
                                           (lf('input_triple_list15'), lf('expected_triple_list15')),
                                           (lf('input_triple_list16'), lf('expected_triple_list16')),
                                           (lf('input_triple_list17'), lf('expected_triple_list17')),
                                           (lf('input_triple_list18'), lf('expected_triple_list18'))])
def test_numerator(true_triple_list, test, expected):
    my_accuracy = Accuracy()
    assert my_accuracy.numerator(true_triple_list, test)== expected['numerator']

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7')),
                                           (lf('input_triple_list8'), lf('expected_triple_list8')),
                                           (lf('input_triple_list9'), lf('expected_triple_list9')),
                                           (lf('input_triple_list10'), lf('expected_triple_list10')),
                                           (lf('input_triple_list11'), lf('expected_triple_list11')),
                                           (lf('input_triple_list12'), lf('expected_triple_list12')),
                                           (lf('input_triple_list13'), lf('expected_triple_list13')),
                                           (lf('input_triple_list14'), lf('expected_triple_list14')),
                                           (lf('input_triple_list15'), lf('expected_triple_list15')),
                                           (lf('input_triple_list16'), lf('expected_triple_list16')),
                                           (lf('input_triple_list17'), lf('expected_triple_list17')),
                                           (lf('input_triple_list18'), lf('expected_triple_list18'))])
def test_denominator(true_triple_list, test, expected):
    my_accuracy = Accuracy()
    assert my_accuracy.denominator(true_triple_list, test)== expected['denominator']

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7')),
                                           (lf('input_triple_list8'), lf('expected_triple_list8')),
                                           (lf('input_triple_list9'), lf('expected_triple_list9')),
                                           (lf('input_triple_list10'), lf('expected_triple_list10')),
                                           (lf('input_triple_list11'), lf('expected_triple_list11')),
                                           (lf('input_triple_list12'), lf('expected_triple_list12')),
                                           (lf('input_triple_list13'), lf('expected_triple_list13')),
                                           (lf('input_triple_list14'), lf('expected_triple_list14')),
                                           (lf('input_triple_list15'), lf('expected_triple_list15')),
                                           (lf('input_triple_list16'), lf('expected_triple_list16')),
                                           (lf('input_triple_list17'), lf('expected_triple_list17')),
                                           (lf('input_triple_list18'), lf('expected_triple_list18'))])
def test_compare_models_overall(true_triple_list, test, expected):
    my_accuracy = Accuracy()
    assert my_accuracy.compare_models(true_triple_list, test).overall == pytest.approx(expected['accuracy'].overall)

@pytest.mark.parametrize('test,expected', [(lf('input_triple_list1'), lf('expected_triple_list1')),
                                           (lf('input_triple_list2'), lf('expected_triple_list2')),
                                           (lf('input_triple_list3'), lf('expected_triple_list3')),
                                           (lf('input_triple_list4'), lf('expected_triple_list4')),
                                           (lf('input_triple_list5'), lf('expected_triple_list5')),
                                           (lf('input_triple_list6'), lf('expected_triple_list6')),
                                           (lf('input_triple_list7'), lf('expected_triple_list7')),
                                           (lf('input_triple_list8'), lf('expected_triple_list8')),
                                           (lf('input_triple_list9'), lf('expected_triple_list9')),
                                           (lf('input_triple_list10'), lf('expected_triple_list10')),
                                           (lf('input_triple_list11'), lf('expected_triple_list11')),
                                           (lf('input_triple_list12'), lf('expected_triple_list12')),
                                           (lf('input_triple_list13'), lf('expected_triple_list13')),
                                           (lf('input_triple_list14'), lf('expected_triple_list14')),
                                           (lf('input_triple_list15'), lf('expected_triple_list15')),
                                           (lf('input_triple_list16'), lf('expected_triple_list16')),
                                           (lf('input_triple_list17'), lf('expected_triple_list17')),
                                           (lf('input_triple_list18'), lf('expected_triple_list18'))])
def test_compare_models_relationships(true_triple_list, test, expected):
    my_accuracy = Accuracy()
    assert my_accuracy.compare_models(true_triple_list, test).relationships == pytest.approx(expected['accuracy'].relationships)

@pytest.mark.xfail
@pytest.mark.parametrize('test', [(lf('input_triple_list7')), (lf('input_triple_list8'))])
def test__exception(true_triple_list, test):
    '''exception is not thrown anymore since we deal with additioanl entities and relations in another way
    '''
    my_accuracy = Accuracy()
    with pytest.raises(ValueError):
        my_accuracy.true_positives(true_triple_list, test)

def test_compare_models_no_mutation(true_triple_list, input_triple_list4, input_triple_list3, input_triple_list1):
    '''running compare_models on different TripleContainers should not change the TripleContainers
    '''
    my_accuracy = Accuracy()
    my_accuracy.compare_models(true_triple_list, input_triple_list4)
    my_accuracy.compare_models(true_triple_list, input_triple_list3)
    assert true_triple_list.get_model_triples() == input_triple_list1.get_model_triples()

def test_compare_models_same_results_relationships(true_triple_list, input_triple_list4, input_triple_list3):
    '''running compare_models on different TripleContainers should not influence the results
    '''
    my_accuracy = Accuracy()
    result_1 = my_accuracy.compare_models(true_triple_list, input_triple_list4)
    my_accuracy.compare_models(true_triple_list, input_triple_list3)
    result_2 = my_accuracy.compare_models(true_triple_list, input_triple_list4)
    assert result_1.relationships == pytest.approx(result_2.relationships)

def test_compare_models_same_results_overall(true_triple_list, input_triple_list4, input_triple_list3):
    '''running compare_models on different TripleContainers should not influence the results
    '''
    my_accuracy = Accuracy()
    result_1 = my_accuracy.compare_models(true_triple_list, input_triple_list4)
    my_accuracy.compare_models(true_triple_list, input_triple_list3)
    result_2 = my_accuracy.compare_models(true_triple_list, input_triple_list4)
    assert result_1.overall == pytest.approx(result_2.overall)

def test_correct_name(true_triple_list, input_triple_list1, expected_triple_list1):
    '''test if output has correct name
    '''
    my_accuracy = Accuracy()
    assert my_accuracy.compare_models(true_triple_list, input_triple_list1).eval_name == expected_triple_list1['accuracy'].eval_name