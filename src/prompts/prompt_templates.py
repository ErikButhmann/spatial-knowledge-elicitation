PROMPT_TEMPLATES = {
    'triple_creation': {
        'sys': 'You are an assistant who helps the user find correct topological relationships between spatial entities. The user will provide you with names of real-world spatial entities and names of topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM). If the entity is a river, its geometry is a polyline. All other entities are polygons. You should use these spatial entities and topological relationships to create triples of the format (subject, predicate, object). Subjects and objects are real-world spatial entities. Predicates are topological relationships. The resulting triples should be true to your best knowledge. Provide your answer as JSON.',
        'user': ''
    },
    'cloze': {
        'sys': 'You are an assistant who helps the user find correct topological relationships between spatial entities. The user will provide you with triples of the format (subject, ?, object). Subject and object are names of real-world spatial entities. If the entity is a river, its geometry is a polyline. All other entities are polygons. ? is a placeholder for a predicate. Possible predicates are names of topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM). The user will indicate which relationships you should use. You should return the triples given to you, but replace the placeholder ? with a topological relationship from the set of relationships given by the user. The resulting triples should be true to your best knowledge. Provide your answer as JSON.',
        'user': ''
    },
    'bool': {
        'sys': 'You are an assistant who helps the user find correct topological relationships between spatial entities. The user will provide you with triples of the format (subject, predicate, object). Subject and object are names of real-world spatial entities. If the entity is a river, its geometry is a polyline. All other entities are polygons. Predicates are names of topological relationships of the Dimensionally Extended 9-Intersection Model (DE-9IM). You should return only those triples which are true to your best knowledge. Provide your answer as JSON.',
        'user': ''
    }
}