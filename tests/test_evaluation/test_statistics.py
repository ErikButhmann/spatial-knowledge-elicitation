import pytest
from pytest_lazy_fixtures import lf

from typing import override

from src.evaluation.binary_classification import BinaryClassification
from src.evaluation.eval_data_types import CountDict
from src.triple_structure.interfaces import AbstractTriple, TripleContainer
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_list import TripleList

class ConcreteBinaryClassification(BinaryClassification):
    '''Concrete Subclass of BinaryClassification. Needed to test methods of BinaryClassification that are not abstract. There are no meaningful implementations
    of the abstract methods in this Subclass either, but this class can be instantiated and therefore we can use it foor testing BinaryClassification.
    '''

    @override
    def numerator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        raise NotImplementedError

    @override
    def denominator[T1: AbstractTriple, T2: AbstractTriple](self, truth: TripleContainer[T1], test: TripleContainer[T2]) -> CountDict:
        raise NotImplementedError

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
def expected_triple_list1() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list2() -> TripleList[Triple]:
    '''tests slightly changed models.
    '''
    triple1 = Triple(subject='Germany', predicate='within', object='Dresden')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def expected_triple_list2() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 2, 'relationships': {'within':1 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 14, 'relationships': {'within':6 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list3() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 14, 'relationships': {'within':6 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list4() -> TripleList[Triple]:
    '''tests TripleList with only one triple thats true.
    '''
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    return TripleList[Triple](triples=[triple2])

@pytest.fixture
def expected_triple_list4() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 2, 'relationships': {'within':1 , 'disjoint':1}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list5() -> TripleList[Triple]:
    '''tests TripleList with only one triple thats false.
    '''
    triple2 = Triple(subject='Germany', predicate='within', object='Berlin')
    return TripleList[Triple](triples=[triple2])

@pytest.fixture
def expected_triple_list5() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 14, 'relationships': {'within':6 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list6() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 11, 'relationships': {'within':5 , 'disjoint':6}}
    false_positive: CountDict = {'overall': 4, 'relationships': {'within':2 , 'disjoint':2}}
    false_negative: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list7() -> TripleList[BoolTriple]:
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
def expected_triple_list7() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 14, 'relationships': {'within':6 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list8() -> TripleList[BoolTriple]:
    '''testing behaviour if there are false Triples. The resulting true triple list is equal to input_triple_list4
    and should have the same results since we only compare true triples
    '''
    triple2 = BoolTriple(triple=Triple(subject='Berlin', predicate='within', object='Germany'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Berlin'), truthful=False)
    triple6 = BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Germany'), truthful=False)
    return TripleList[BoolTriple](triples=[triple2, triple5, triple6])

@pytest.fixture
def expected_triple_list8() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 2, 'relationships': {'within':1 , 'disjoint':1}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list9() -> TripleList[BoolTriple]:
    '''testing behaviour if there are false Triples. The resulting true triple list is equal to input_triple_list5
    and should have the same results since we only compare true triples
    '''
    triple2 = BoolTriple(triple=Triple(subject='Germany', predicate='within', object='Berlin'), truthful=True)
    triple5 = BoolTriple(triple=Triple(subject='Dresden', predicate='within', object='Berlin'), truthful=False)
    triple6 = BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Germany'), truthful=False)
    return TripleList[BoolTriple](triples=[triple2, triple5, triple6])

@pytest.fixture
def expected_triple_list9() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 14, 'relationships': {'within':6 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list10() -> TripleList[Triple]:
    '''model with additional entity as an object
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='disjoint', object='Bremen')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list10() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':0 , 'disjoint':1}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list11() -> TripleList[Triple]:
    '''model with additional relationship
    '''
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='crosses', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def expected_triple_list11() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':0 , 'disjoint':0, 'crosses':1}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint', 'crosses'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list12() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':0 , 'disjoint':0, 'contains':1}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint', 'contains'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list13() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 2, 'relationships': {'within':1 , 'disjoint':0, 'contains':1}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint', 'contains'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list14() -> TripleList[Triple]:
    '''model with additional entity and additional relation and no other triples
    '''
    triple4 = Triple(subject='Dresden', predicate='within', object='Bremen')
    triple5 = Triple(subject='Dresden', predicate='contains', object='Berlin')
    triple6 = Triple(subject='Hamburg', predicate='within', object='Dresden')
    return TripleList[Triple](triples=[triple4, triple5, triple6])

@pytest.fixture
def expected_triple_list14() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':0, 'contains':1}}
    false_negative: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    pred_union = {'within', 'disjoint', 'contains'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list15() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':1 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list16() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 1, 'relationships': {'within':0 , 'disjoint':0, 'contains':1}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint', 'contains'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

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
def expected_triple_list17() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 2, 'relationships': {'within':0 , 'disjoint':0, 'contains':2}}
    false_negative: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    pred_union = {'within', 'disjoint', 'contains'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}

@pytest.fixture
def input_triple_list18() -> TripleList[Triple]:
    '''completely empty triple list
    '''
    return TripleList[Triple](triples=[])

@pytest.fixture
def expected_triple_list18() -> dict[str,CountDict | set[str]]:
    true_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    true_negative: CountDict = {'overall': 15, 'relationships': {'within':7 , 'disjoint':8}}
    false_positive: CountDict = {'overall': 0, 'relationships': {'within':0 , 'disjoint':0}}
    false_negative: CountDict = {'overall': 3, 'relationships': {'within':2 , 'disjoint':1}}
    pred_union = {'within', 'disjoint'}
    return {'true_positive': true_positive, 'true_negative':true_negative, 'false_positive':false_positive, 'false_negative': false_negative, 'predicate_union': pred_union}


@pytest.fixture
def entities_exception_triple_list() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='disjoint', object='Bremen')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

@pytest.fixture
def predicates_exception_triple_list() -> TripleList[Triple]:
    triple1 = Triple(subject='Dresden', predicate='within', object='Germany')
    triple2 = Triple(subject='Berlin', predicate='within', object='Germany')
    triple3 = Triple(subject='Dresden', predicate='disjoint', object='Berlin')
    triple4 = Triple(subject='Dresden', predicate='crosses', object='Berlin')
    return TripleList[Triple](triples=[triple1, triple2, triple3, triple4])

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
def test_true_positives(true_triple_list, test, expected):
    my_bin_class = ConcreteBinaryClassification()
    assert my_bin_class.true_positives(true_triple_list, test)== expected['true_positive']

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
def test_true_negatives(true_triple_list, test, expected):
    my_bin_class = ConcreteBinaryClassification()
    assert my_bin_class.true_negatives(true_triple_list, test)== expected['true_negative']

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
def test_false_positives(true_triple_list, test, expected):
    my_bin_class = ConcreteBinaryClassification()
    assert my_bin_class.false_positives(true_triple_list, test)== expected['false_positive']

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
def test_false_negatives(true_triple_list, test, expected):
    my_bin_class = ConcreteBinaryClassification()
    assert my_bin_class.false_negatives(true_triple_list, test)== expected['false_negative']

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
def test_get_predicate_union(true_triple_list, test, expected):
    my_bin_class = ConcreteBinaryClassification()
    assert my_bin_class._get_predicate_union(true_triple_list, test) == expected['predicate_union']

@pytest.mark.xfail
@pytest.mark.parametrize('test', [(lf('entities_exception_triple_list')), (lf('predicates_exception_triple_list'))])
def test_true_positives_exception(true_triple_list, test):
    '''functions do not throw exceptions anymore if test has more entities or predicates than truth. Instead these
    are handled as FPs.
    '''
    my_bin_class = ConcreteBinaryClassification()
    with pytest.raises(ValueError):
        my_bin_class.true_positives(true_triple_list, test)

@pytest.mark.xfail
@pytest.mark.parametrize('test', [(lf('entities_exception_triple_list')), (lf('predicates_exception_triple_list'))])
def test_true_negatives_exception(true_triple_list, test):
    '''functions do not throw exceptions anymore if test has more entities or predicates than truth. Instead these
    are handled as FPs.
    '''
    my_bin_class = ConcreteBinaryClassification()
    with pytest.raises(ValueError):
        my_bin_class.true_negatives(true_triple_list, test)

@pytest.mark.xfail
@pytest.mark.parametrize('test', [(lf('entities_exception_triple_list')), (lf('predicates_exception_triple_list'))])
def test_false_positives_exception(true_triple_list, test):
    '''functions do not throw exceptions anymore if test has more entities or predicates than truth. Instead these
    are handled as FPs.
    '''
    my_bin_class = ConcreteBinaryClassification()
    with pytest.raises(ValueError):
        my_bin_class.false_positives(true_triple_list, test)

@pytest.mark.xfail
@pytest.mark.parametrize('test', [(lf('entities_exception_triple_list')), (lf('predicates_exception_triple_list'))])
def test_false_negatives_exception(true_triple_list, test):
    '''functions do not throw exceptions anymore if test has more entities or predicates than truth. Instead these
    are handled as FPs.
    '''
    my_bin_class = ConcreteBinaryClassification()
    with pytest.raises(ValueError):
        my_bin_class.false_negatives(true_triple_list, test)
