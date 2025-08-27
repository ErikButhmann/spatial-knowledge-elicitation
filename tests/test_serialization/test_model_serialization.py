import pytest
from pytest_lazy_fixtures import lf

from datetime import datetime

from src.serialization.result_serialization import TripleListSerialization, ModelSource, TokenUsage
from src.triple_structure.triple import BoolTriple, Triple
from src.triple_structure.triple_list import TripleList


# fixtures
@pytest.fixture
def datetime1() -> datetime:
    return datetime(year=2025, month=7, day=12, hour=12, minute=15, second=0, microsecond=0)

@pytest.fixture
def triple1() -> Triple:
    return Triple(subject='Dresden', predicate='within', object='Germany')

@pytest.fixture
def triple2() -> Triple:
    return Triple(subject='Berlin', predicate='within', object='Germany')

@pytest.fixture
def triple3() -> Triple:
    return Triple(subject='Dresden', predicate='disjoint', object='Berlin')

@pytest.fixture
def bool_triple1(triple1) -> BoolTriple:
    return BoolTriple(triple=triple1, truthful=True)

@pytest.fixture
def bool_triple2(triple2) -> BoolTriple:
    return BoolTriple(triple=triple2, truthful=True)

@pytest.fixture
def bool_triple3(triple3) -> BoolTriple:
    return BoolTriple(triple=triple3, truthful=True)

@pytest.fixture
def bool_triple4() -> BoolTriple:
    return BoolTriple(triple=Triple(subject='Dresden', predicate='disjoint', object='Saxony'), truthful=False)

@pytest.fixture
def bool_triple5() -> BoolTriple:
    return BoolTriple(triple=Triple(subject='Dresden', predicate='crosses', object='Saxony'), truthful=False)

@pytest.fixture
def triple_list(triple1, triple2, triple3) -> TripleList[Triple]:
    return TripleList[Triple](triples=[triple1, triple2, triple3])

@pytest.fixture
def bool_triple_list(bool_triple1, bool_triple2, bool_triple3, bool_triple4, bool_triple5) -> TripleList[BoolTriple]:
    return TripleList[BoolTriple](triples=[bool_triple1, bool_triple2, bool_triple3, bool_triple4, bool_triple5])

@pytest.fixture
def model_source() -> ModelSource:
    return ModelSource(source_name='test_llm', prompt_type='test_prompt')

@pytest.fixture
def seria_triple_list_legacy(datetime1, model_source, triple_list) -> TripleListSerialization[Triple]:
    return TripleListSerialization[Triple](serial_datetime=datetime1, model_source=model_source, model_triples=triple_list)

@pytest.fixture
def seria_triple_list_tokens(datetime1, model_source, triple_list) -> TripleListSerialization[Triple]:
    return TripleListSerialization[Triple](serial_datetime=datetime1, model_source=model_source, token_usage=TokenUsage(input_tokens=6, output_tokens=2, all_tokens=8), model_triples=triple_list)

@pytest.fixture
def seria_bool_triple_list_legacy(datetime1, model_source, bool_triple_list) -> TripleListSerialization[BoolTriple]:
    return TripleListSerialization[BoolTriple](serial_datetime=datetime1, model_source=model_source, model_triples=bool_triple_list)

@pytest.fixture
def seria_bool_triple_list_tokens(datetime1, model_source, bool_triple_list) -> TripleListSerialization[BoolTriple]:
    return TripleListSerialization[BoolTriple](serial_datetime=datetime1, model_source=model_source, token_usage=TokenUsage(input_tokens=6, output_tokens=2, all_tokens=8), model_triples=bool_triple_list)

@pytest.fixture
def file_content_triple_list_load_legacy() -> str:
    return '{"serial_datetime":"2025-07-12T12:15:00","model_source":{"source_name":"test_llm","prompt_type":"test_prompt"},"model_triples":{"triples":[{"subject":"Dresden","predicate":"within","object":"Germany"},{"subject":"Berlin","predicate":"within","object":"Germany"},{"subject":"Dresden","predicate":"disjoint","object":"Berlin"}]}}'

@pytest.fixture
def file_content_triple_list_save_legacy() -> str:
    return '{"serial_datetime":"2025-07-12T12:15:00","model_source":{"source_name":"test_llm","prompt_type":"test_prompt"},"token_usage":{"input_tokens":null,"output_tokens":null,"all_tokens":null},"model_triples":{"triples":[{"subject":"Dresden","predicate":"within","object":"Germany"},{"subject":"Berlin","predicate":"within","object":"Germany"},{"subject":"Dresden","predicate":"disjoint","object":"Berlin"}]}}'

@pytest.fixture
def file_content_triple_list_tokens() -> str:
    return '{"serial_datetime":"2025-07-12T12:15:00","model_source":{"source_name":"test_llm","prompt_type":"test_prompt"},"token_usage":{"input_tokens":6,"output_tokens":2,"all_tokens":8},"model_triples":{"triples":[{"subject":"Dresden","predicate":"within","object":"Germany"},{"subject":"Berlin","predicate":"within","object":"Germany"},{"subject":"Dresden","predicate":"disjoint","object":"Berlin"}]}}'

@pytest.fixture
def file_content_bool_triple_list_load_legacy() -> str:
    return '{"serial_datetime":"2025-07-12T12:15:00","model_source":{"source_name":"test_llm","prompt_type":"test_prompt"},"model_triples":{"triples":[{"triple":{"subject":"Dresden","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Berlin","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Berlin"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Saxony"},"truthful":false},{"triple":{"subject":"Dresden","predicate":"crosses","object":"Saxony"},"truthful":false}]}}'

@pytest.fixture
def file_content_bool_triple_list_save_legacy() -> str:
    return '{"serial_datetime":"2025-07-12T12:15:00","model_source":{"source_name":"test_llm","prompt_type":"test_prompt"},"token_usage":{"input_tokens":null,"output_tokens":null,"all_tokens":null},"model_triples":{"triples":[{"triple":{"subject":"Dresden","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Berlin","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Berlin"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Saxony"},"truthful":false},{"triple":{"subject":"Dresden","predicate":"crosses","object":"Saxony"},"truthful":false}]}}'

@pytest.fixture
def file_content_bool_triple_list_tokens() -> str:
    return '{"serial_datetime":"2025-07-12T12:15:00","model_source":{"source_name":"test_llm","prompt_type":"test_prompt"},"token_usage":{"input_tokens":6,"output_tokens":2,"all_tokens":8},"model_triples":{"triples":[{"triple":{"subject":"Dresden","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Berlin","predicate":"within","object":"Germany"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Berlin"},"truthful":true},{"triple":{"subject":"Dresden","predicate":"disjoint","object":"Saxony"},"truthful":false},{"triple":{"subject":"Dresden","predicate":"crosses","object":"Saxony"},"truthful":false}]}}'

# tests
@pytest.mark.parametrize('test_value,expected', [(lf('seria_triple_list_legacy'), lf('file_content_triple_list_save_legacy')), (lf('seria_bool_triple_list_legacy'), lf('file_content_bool_triple_list_save_legacy')), (lf('seria_triple_list_tokens'), lf('file_content_triple_list_tokens')), (lf('seria_bool_triple_list_tokens'), lf('file_content_bool_triple_list_tokens'))])
def test_save(test_value, expected, tmp_path):
    f = tmp_path / 'test_save.json'
    test_value.save(str(f))
    with open(f,mode='r', encoding="utf-8") as loaded_file:
            loaded_model = loaded_file.read()
    assert loaded_model == expected

@pytest.mark.parametrize('test_value', [(lf('seria_triple_list_legacy')), (lf('seria_bool_triple_list_legacy')), (lf('seria_triple_list_tokens')), (lf('seria_bool_triple_list_tokens'))])
def test_save_wrong_file(test_value, tmp_path):
    f = tmp_path / 'test_save.txt'
    with pytest.raises(ValueError):
        test_value.save(str(f))

@pytest.mark.parametrize('test_value,expected', [(lf('file_content_triple_list_load_legacy'), lf('seria_triple_list_legacy')), (lf('file_content_bool_triple_list_load_legacy'), lf('seria_bool_triple_list_legacy')), (lf('file_content_triple_list_tokens'), lf('seria_triple_list_tokens')), (lf('file_content_bool_triple_list_tokens'), lf('seria_bool_triple_list_tokens'))])
def test_load(test_value, expected, tmp_path):
    f = tmp_path / 'test_load.json'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write(test_value)
    assert expected.__class__.load(str(f)) == expected

@pytest.mark.parametrize('test_value', [(lf('seria_triple_list_legacy')), (lf('seria_bool_triple_list_legacy')), (lf('seria_triple_list_tokens')), (lf('seria_bool_triple_list_tokens'))])
def test_load_wrong_file(test_value, tmp_path):
    f = tmp_path / 'test_load.txt'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write('some unimportant text')
    with pytest.raises(ValueError):
        test_value.__class__.load(str(f))
