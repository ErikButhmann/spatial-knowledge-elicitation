from typing import override
from src.prompts.base_prompt import BasePrompt
from src.prompts.prompt_templates import PROMPT_TEMPLATES
from src.triple_structure.interfaces import AbstractTriple

class ClozePrompt(BasePrompt):
    '''
    Implementation of the abstract BasePrompt class. Provides a prompt that asks
    the LLM to fill in a gap in a triple. This class is part of a TemplateMethod pattern.
    '''

    @override
    def get_sys_content(self) -> str:
        '''
        Returns the system-part of the prompt which gives general instructions.
        In this prompt type the llm is asked to fill a gap in a triple provided by the user.

        Returns:
            str: system prompt
        '''
        return PROMPT_TEMPLATES['cloze']['sys']

    @override
    def get_user_content(self) -> str:
        '''
        Returns the user-part of the prompt which prompts for specific things.
        For this prompt type the user provides a list of triples, that have a "?" instead of a predicate.

        Returns:
            str: user prompt
        '''
        def generate_cloze_triple(triple: AbstractTriple) -> str:
            # helper function to create a cloze prompt for an input triple
            return '(' + triple.get_subject() + ', ? , ' + triple.get_object() + ')'
        return 'Relationships: ' + ', '.join([pred for pred in self.ground_truth.get_model_predicates()]) + '. Triples: ' + '; '.join([generate_cloze_triple(triple) for triple in self.ground_truth.get_model_triples()])
