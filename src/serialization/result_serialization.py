from abc import ABC
from datetime import datetime
from typing import Self, override

from pydantic import BaseModel, Field, ConfigDict

from src.evaluation.eval_data_types import EvalReport
from src.serialization.interfaces import serializable
from src.triple_structure.interfaces import AbstractTriple
from src.triple_structure.triple_list import TripleList

class AbstractSerialization(BaseModel, serializable, ABC):
    '''Basic abstract class for serialization. Provides implementations for saving and
    loading as well as a automatically filled date-field. Subclasses can extend this class
    by adding more fields.
    '''
    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    serial_datetime: datetime = Field(frozen=True, default_factory=datetime.now)

    @override
    def save(self, filepath: str) -> None:
        '''
        Save the Pydantic Model as a json file.

        Args:
            filepath (str): path to the file to save the Model to. Must be a json-file.
        '''
        if not filepath.endswith('.json'):
            raise ValueError('file must be a .json-file')
        with open(filepath,mode='w', encoding="utf-8") as f:
            f.write(self.model_dump_json())

    @override
    @classmethod
    def load(cls, filepath: str) -> Self:
        '''Load a pydantic model from a (json) file.

        Args:
            filepath (str): path to the file to load the Model from. Must be a json-file.

        Returns:
            AbstractSerialization: a new instance of the corresponding pydantic model.
        '''
        # the return type is a shorthand for introducing a type variable with the current
        # class as the upper bound. This allows type-checker to get the correct type without
        # the need to overwrite this method in subclasses
        if not filepath.endswith('.json'):
            raise ValueError('file must be a .json-file')
        with open(filepath,mode='r', encoding="utf-8") as f:
            loaded_model = f.read()
        return cls.model_validate_json(loaded_model)


class ModelSource(BaseModel):
    '''Pydantic Model that can be used to keep track of the source of a model of
    entities and relationships. In particular this class can be instantiated to
    describe a prompt request made towards an LLM.

    Args:
        source_name (str):  name of the source a model originates from. Could be
                            the name of an LLM or 'ground_truth' for example.
        prompt_type (str):  if 'source_name' is the name of an LLM 'prompt_type'
                            can be used to describe the type of prompt used to
                            elicitate the model of entities and relationships from
                            the LLM. If 'source_name' is 'ground_truth' 'prompt_type'
                            should be an empty string.
    '''
    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    source_name: str = Field(frozen=True)
    prompt_type: str = Field(frozen=True)


class TokenUsage(BaseModel):
    '''Pydantic Model that can be used to store the token usage of an LLM.

    Args:
        input_tokens (int|None):    the number of input tokens reported by
                                    the LLM. This number represents the size
                                    of the prompt after tokenization.
        output_tokens (int|None):   the number of output tokens reported by
                                    the LLM. This number represents the size
                                    of the LLM's answer.
        all_tokens (int|None):      the overall number of tokens. This number
                                    is important relating to LLMs' context windows.
    '''

    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    input_tokens: int|None = Field(frozen=True, default=None)
    output_tokens: int|None = Field(frozen=True, default=None)
    all_tokens: int|None = Field(frozen=True, default=None)


class TripleListSerialization[T: AbstractTriple](AbstractSerialization):
    '''Pydantic Model that can be used to serialize TripleLists, i.e. models
    of entities and relationships. This is a concrete subclass of the AbstractSerialization
    class and it can therefore be used to save and load TripleLists to and from a file.
    A description of the source of the TripleList and the datetime should be passed
    as metadata too.
    The generic parameter T should always be provided (must be a concrete subtype of
    AbstractTriple). Otherwise loading and saving can fail.

    Args:
        serial_datetime (datetime):         date and time of the instantiation of this
                                            Serialization class. Will be filled automatically
                                            with the current time and date if not provided.
        model_source (ModelSource):         description of the source of the TripleContainer
                                            using an instance of the ModelSource class.
        token_usage (TokenUsage):           information about the token usage if the model source
                                            is an LLM. Uses an instance of the TokenUsage
                                            class. Defaults to None values for token counts.
                                            This ensures backward compatibility.
        model_triples (TripleList[T]):      the actual TripleList with the triples used as
                                            a model of entities and relationships. Must be a
                                            concrete implementation of the abstract TripleList
                                            class.
    '''
    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    model_source: ModelSource = Field(frozen=True)
    token_usage: TokenUsage = Field(frozen=True, default=TokenUsage())
    model_triples: TripleList[T] = Field(frozen=True)


class EvalSerialization(AbstractSerialization):
    '''Pydantic Model that can be used to serialize the results of a TripleContainer
    evaluation. In general an evaluation run is the same as the comparison of two
    models of entities and relationships. This class provides a common structure to
    save and load such comparisons. This is a concrete subclass of the
    AbstractSerialization class.

    Args:
        serial_datetime (datetime):     date and time of the instantiation of this
                                        Serialization class. Will be filled automatically
                                        with the current time and date if not provided.
        model_source1 (ModelSource):    description of the first TripleContainer (i.e.
                                        model of entities and relationships) used for the
                                        evaluation. Uses the ModelSource class for this.
        model_source2 (ModelSource):    description of the second TripleContainer (i.e.
                                        model of entities and relationships) used for the
                                        evaluation. Uses the ModelSource class for this.
        std_dev (EvalReport):           standard deviation of the evaluation results. Often
                                        an evaluation is run more than once with different
                                        responses of the same model source. This field should
                                        hold the values of the standard deviation for these runs.
        mean (EvalReport):              mean of the evaluation results. Often an evaluation is
                                        run more than once with different responses of the same
                                        model source. This field should hold the values of the
                                        mean for these runs.
        median (EvalReport):            median of the evaluation results. Often an evaluation is
                                        run more than once with different responses of the same
                                        model source. This field should hold the values of the
                                        median for these runs.
        pop (int):                      number of evaluation runs used for the calculation of
                                        the mean and the standard deviation
        count_None (EvalReport):        count of Nones which occured during calculation of mean and 
                                        standard deviation. Nones cannot be used in the calculation
                                        and will be ommitted. Because of this, we a value of 0 for the
                                        standard deviation could indicate that all values are equal
                                        or that all values but one are None. To distinguish these cases
                                        one can consult this Field.
        eval_name (str):                name of the evaluation method used. The same as the
                                        name used in the 'std_dev' and 'mean' Field. If ommited
                                        the name of the evaluation method in the 'mean' Field
                                        will be used
    '''
    # frozen models can be used in sets if all attributes are frozen too
    model_config = ConfigDict(frozen=True)

    model_source1: ModelSource = Field(frozen=True)
    model_source2: ModelSource = Field(frozen=True)
    std_dev: EvalReport = Field(frozen=True)
    mean: EvalReport = Field(frozen=True)
    median: EvalReport = Field(frozen=True)
    pop: int = Field(frozen=True)
    count_None: EvalReport = Field(frozen=True)
    eval_name: str = Field(frozen=True, default_factory=lambda data: data['mean'].eval_name)
