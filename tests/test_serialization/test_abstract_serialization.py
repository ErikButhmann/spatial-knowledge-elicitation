import pytest

from time import sleep
from datetime import datetime

from src.serialization.result_serialization import AbstractSerialization

class ConcreteSerialization(AbstractSerialization):
    '''Concrete Subclass of AbstractSerialization. Needed for testing purposes to avoid
    instantiation of an abstract class.
    '''

# fixtures
@pytest.fixture
def datetime1() -> datetime:
    return datetime(year=2025, month=7, day=12, hour=12, minute=15, second=0, microsecond=0)

@pytest.fixture
def datetime2() -> datetime:
    return datetime(year=2025, month=7, day=12, hour=12, minute=15, second=0, microsecond=0)

@pytest.fixture
def seria1(datetime1) -> ConcreteSerialization:
    '''the same as seria2 but different identity
    '''
    return ConcreteSerialization(serial_datetime=datetime1)

@pytest.fixture
def seria2(datetime2) -> ConcreteSerialization:
    '''the same as seria1 but different identity
    '''
    return ConcreteSerialization(serial_datetime=datetime2)

@pytest.fixture
def file_content() -> str:
     return '{"serial_datetime":"2025-07-12T12:15:00"}'


# tests
def test_initialize_date_manual(seria1, seria2):
    '''two different objects with same date are equal
    '''
    assert seria1 == seria2

def test_initialize_date_default():
    '''getting current time works as expected
    '''
    seria1 = ConcreteSerialization()
    sleep(1.2)
    seria2 = ConcreteSerialization()
    assert seria1.serial_datetime != seria2.serial_datetime

def test_save(seria1, file_content, tmp_path):
    f = tmp_path / 'test_save.json'
    seria1.save(str(f))
    with open(f,mode='r', encoding="utf-8") as loaded_file:
            loaded_model = loaded_file.read()
    assert loaded_model == file_content

def test_save_wrong_file(seria1, tmp_path):
    f = tmp_path / 'test_save.txt'
    with pytest.raises(ValueError):
        seria1.save(str(f))

def test_load(file_content, seria1, tmp_path):
    f = tmp_path / 'test_load.json'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write(file_content)
    assert seria1.__class__.load(str(f)) == seria1

def test_load_wrong_file(seria1, tmp_path):
    f = tmp_path / 'test_load.txt'
    with open(f,mode='w', encoding="utf-8") as loaded_file:
            loaded_file.write('some unimportant text')
    with pytest.raises(ValueError):
        seria1.load(str(f))