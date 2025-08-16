import pytest
from pytest_lazy_fixtures import lf

from shapely import Polygon
import geopandas as geo_pd

from src.triple_structure.triple_container_generator import TripleListDfGenerator
from src.triple_structure.triple import Triple
from src.triple_structure.triple_list import TripleList

# fixtures
@pytest.fixture
def geo_df1() -> geo_pd.GeoDataFrame:
    a = Polygon([(1,1), (4,1), (4,5), (1,5)])
    b = Polygon([(2,3), (3,3), (3,4), (2,4)])
    c = Polygon([(2,1.5), (3,2.5), (2,2.5)])
    d = Polygon([(2,1.5), (3,1.5), (3,2.5)])
    data = {'names': ['A', 'B', 'C', 'D'], 'geometry': [a, b, c, d]}
    return geo_pd.GeoDataFrame(data)

@pytest.fixture
def geo_df2() -> geo_pd.GeoDataFrame:
    a = Polygon([(1,2), (2,2), (2,3), (1,3)])
    b = Polygon([(3,1), (4,1), (4,2), (3,2)])
    data = {'names': ['A', 'B'], 'geometry': [a, b]}
    return geo_pd.GeoDataFrame(data)

@pytest.fixture
def geo_df3() -> geo_pd.GeoDataFrame:
    a = Polygon([(1,2), (2,2), (2,3), (1,3)])
    b = Polygon([(3,1), (4,1), (4,2), (3,2)])
    c = Polygon([(4,1), (6,1), (6,2), (4,2)])
    data = {'names': ['A', 'B', 'C'], 'geometry': [a, b, c]}
    return geo_pd.GeoDataFrame(data)

@pytest.fixture
def within_triple_list1() -> list[Triple]:
    triple1 = Triple(subject='B', predicate='within', object='A')
    triple2 = Triple(subject='C', predicate='within', object='A')
    triple3 = Triple(subject='D', predicate='within', object='A')
    triple5 = Triple(subject='A', predicate='within', object='A')
    triple6 = Triple(subject='B', predicate='within', object='B')
    triple7 = Triple(subject='C', predicate='within', object='C')
    triple8 = Triple(subject='D', predicate='within', object='D')
    return [triple1, triple2, triple3, triple5, triple6, triple7, triple8]

@pytest.fixture
def disjoint_triple_list1() -> list[Triple]:
    triple1 = Triple(subject='B', predicate='disjoint', object='C')
    triple2 = Triple(subject='C', predicate='disjoint', object='B')
    triple3 = Triple(subject='D', predicate='disjoint', object='B')
    triple4 = Triple(subject='B', predicate='disjoint', object='D')
    return [triple1, triple2, triple3, triple4]

@pytest.fixture
def touches_triple_list1() -> list[Triple]:
    triple1 = Triple(subject='D', predicate='touches', object='C')
    triple2 = Triple(subject='C', predicate='touches', object='D')
    return [triple1, triple2]

@pytest.fixture
def touches_within_triple_list1(within_triple_list1, touches_triple_list1) -> list[Triple]:
    out_list = within_triple_list1.copy()
    out_list.extend(touches_triple_list1)
    return out_list

@pytest.fixture
def within_triple_list2() -> list[Triple]:
    triple5 = Triple(subject='A', predicate='within', object='A')
    triple6 = Triple(subject='B', predicate='within', object='B')
    return [triple5, triple6]

@pytest.fixture
def disjoint_triple_list2() -> list[Triple]:
    triple1 = Triple(subject='B', predicate='disjoint', object='A')
    triple2 = Triple(subject='A', predicate='disjoint', object='B')
    return [triple1, triple2]

@pytest.fixture
def touches_triple_list2() -> list[Triple]:
    return []

@pytest.fixture
def touches_within_triple_list2(within_triple_list2, touches_triple_list2) -> list[Triple]:
    out_list = within_triple_list2.copy()
    out_list.extend(touches_triple_list2)
    return out_list

@pytest.fixture
def within_triple_list3() -> list[Triple]:
    triple5 = Triple(subject='A', predicate='within', object='A')
    triple6 = Triple(subject='B', predicate='within', object='B')
    triple7 = Triple(subject='C', predicate='within', object='C')
    return [triple5, triple6, triple7]

@pytest.fixture
def disjoint_triple_list3() -> list[Triple]:
    triple1 = Triple(subject='B', predicate='disjoint', object='A')
    triple2 = Triple(subject='A', predicate='disjoint', object='B')
    triple3 = Triple(subject='A', predicate='disjoint', object='C')
    triple4 = Triple(subject='C', predicate='disjoint', object='A')
    return [triple1, triple2, triple3, triple4]

@pytest.fixture
def touches_triple_list3() -> list[Triple]:
    triple1 = Triple(subject='B', predicate='touches', object='C')
    triple2 = Triple(subject='C', predicate='touches', object='B')
    return [triple1, triple2]

@pytest.fixture
def touches_within_triple_list3(within_triple_list3, touches_triple_list3) -> list[Triple]:
    out_list = within_triple_list3.copy()
    out_list.extend(touches_triple_list3)
    return out_list

# tests
@pytest.mark.parametrize('entities,functions,expected', [(lf('geo_df1'),[geo_pd.GeoSeries.touches], lf('touches_triple_list1')),
                                                        (lf('geo_df1'),[geo_pd.GeoSeries.within], lf('within_triple_list1')),
                                                        (lf('geo_df1'),[geo_pd.GeoSeries.disjoint], lf('disjoint_triple_list1')),
                                                        (lf('geo_df1'),[geo_pd.GeoSeries.within, geo_pd.GeoSeries.touches], lf('touches_within_triple_list1')),
                                                        (lf('geo_df2'),[geo_pd.GeoSeries.touches], lf('touches_triple_list2')),
                                                        (lf('geo_df2'),[geo_pd.GeoSeries.within], lf('within_triple_list2')),
                                                        (lf('geo_df2'),[geo_pd.GeoSeries.disjoint], lf('disjoint_triple_list2')),
                                                        (lf('geo_df2'),[geo_pd.GeoSeries.within, geo_pd.GeoSeries.touches], lf('touches_within_triple_list2')),
                                                        (lf('geo_df3'),[geo_pd.GeoSeries.touches], lf('touches_triple_list3')),
                                                        (lf('geo_df3'),[geo_pd.GeoSeries.within], lf('within_triple_list3')),
                                                        (lf('geo_df3'),[geo_pd.GeoSeries.disjoint], lf('disjoint_triple_list3')),
                                                        (lf('geo_df3'),[geo_pd.GeoSeries.within, geo_pd.GeoSeries.touches], lf('touches_within_triple_list3'))])
def test_create_triple_container(entities, functions, expected):
    generator = TripleListDfGenerator(geom_col='geometry', name_col='names')
    new_triple_list = generator.create_triple_container(entities, functions)
    expected_triple_list = TripleList[Triple](triples=expected)
    assert new_triple_list.get_all_triples() == expected_triple_list.get_all_triples()