PROMPT_TEMPLATES = {
    'triple_creation': {
        'sys': 'Create triples of the format (subject, predicate, object). Subject and object are real-world spatial entities. Predicates are spatial topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM). Provide all triples that are true in your opinion. Entities and relationships are provided by the user. Provide your answer as JSON.',
        'user': ''
    },
    'cloze': {
        'sys': 'You will receive triples of the format (subject, ?, object). Subject and object are real-world spatial entities. ? is a placeholder for a predicate. Possible predicates are a subset of the spatial topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM). Provide the triples given to you but replace the placeholder ? with a predicate. The resulting triples should be true to your best knowledge. The user will define which relationships you can use. Provide your answer as JSON.',
        'user': ''
    },
    'bool': {
        'sys': 'You will receive triples of the format (subject, predicate, object). Subject and object are real-world spatial entities. Predicates are spatial topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM). Indicate if you think it is true or false for each triple. Provide your answer as JSON.',
        'user': ''
    }
}