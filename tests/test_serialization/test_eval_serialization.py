import pytest
from pytest_lazy_fixtures import lf

from datetime import datetime

from src.evaluation.eval_data_types import EvalReport
from src.serialization.result_serialization import EvalSerialization, ModelSource


# fixtures
@pytest.fixture
def datetime1() -> datetime:
    return datetime(year=2025, month=7, day=12, hour=12, minute=15, second=0, microsecond=0)

@pytest.fixture
def model_source1() -> ModelSource:
    return ModelSource(source_name='test_llm1', prompt_type='test_prompt')

@pytest.fixture
def model_source2() -> ModelSource:
    return ModelSource(source_name='test_llm2', prompt_type='test_prompt')

@pytest.fixture
def deviation() -> EvalReport:
    return EvalReport(eval_name='test_evaluation', overall=0.15, relationships={'within':0.1, 'disjoint': 0.2})

@pytest.fixture
def mean() -> EvalReport:
    return EvalReport(eval_name='test_evaluation', overall=0.4, relationships={'within':0.3, 'disjoint': 0.5})

@pytest.fixture
def median() -> EvalReport:
    return EvalReport(eval_name='test_evaluation', overall=0.5, relationships={'within':0.3, 'disjoint': 0.6})

@pytest.fixture
def count_None() -> EvalReport:
    return EvalReport(eval_name='test_evaluation', overall=0, relationships={'within':2, 'disjoint': 0})

@pytest.fixture
def seria_eval(datetime1, model_source1, model_source2, deviation, mean, median, count_None) -> EvalSerialization:
    return EvalSerialization(serial_datetime=datetime1, model_source1=model_source1, model_source2=model_source2, std_dev=deviation, mean=mean, median=median, pop=10, count_None=count_None)

@pytest.fixture
def file_content_eval() -> str:
     return '{"serial_datetime":"2025-07-12T12:15:00","model_source1":{"source_name":"test_llm1","prompt_type":"test_prompt"},"model_source2":{"source_name":"test_llm2","prompt_type":"test_prompt"},"std_dev":{"eval_name":"test_evaluation","overall":0.15,"relationships":{"within":0.1,"disjoint":0.2}},"mean":{"eval_name":"test_evaluation","overall":0.4,"relationships":{"within":0.3,"disjoint":0.5}},"median":{"eval_name":"test_evaluation","overall":0.5,"relationships":{"within":0.3,"disjoint":0.6}},"pop":10,"count_None":{"eval_name":"test_evaluation","overall":0.0,"relationships":{"within":2.0,"disjoint":0.0}},"eval_name":"test_evaluation"}'


# tests
def test_save(seria_eval, file_content_eval, tmp_path):
    f = tmp_path / 'test_save.json'
    seria_eval.save(str(f))
    with open(f,mode='r', encoding="utf-8") as loaded_file:
            loaded_model = loaded_file.read()
    assert loaded_model == file_content_eval

def test_save_wrong_file(seria_eval, tmp_path):
    f = tmp_path / 'test_save.txt'
    with pytest.raises(ValueError):
        seria_eval.save(str(f))

def test_load(file_content_eval, seria_eval, tmp_path):
    f = tmp_path / 'test_load.json'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write(file_content_eval)
    assert seria_eval.__class__.load(str(f)) == seria_eval

def test_load_wrong_file(seria_eval, tmp_path):
    f = tmp_path / 'test_load.txt'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write('some unimportant text')
    with pytest.raises(ValueError):
        seria_eval.__class__.load(str(f))
