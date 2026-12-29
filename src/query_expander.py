"""
Domain-specific query expansion for GraphRAG.
Maps unrecognized concepts to related graph entities.
"""


class QueryExpander:

    def __init__(self):
        self.expansion_map = {
            "message passing": [
                "MPI",
                "Distributed Memory"
            ],
            "message passing interface": [
                "MPI"
            ],
            "gpu computing": [
                "GPU",
                "CUDA"
            ],
            "mutex": [
                "Mutual Exclusion"
            ],
            "cache locality": [
                "Data Locality",
                "Cache Memory"
            ],
            "high performance computing cluster": [
                "High Performance Computing",
                "Cluster Computing"
            ],
            "fault recovery": [
                "Checkpointing",
                "Recovery Time"
            ]
        }

    def expand(self, entity_names: list[str]) -> list[str]:
        """Expand concepts while preserving original entities."""

        expanded = list(entity_names)

        for name in entity_names:
            normalized = " ".join(
                name.lower().replace("-", " ").split()
            )

            related = self.expansion_map.get(normalized, [])

            for concept in related:
                if concept not in expanded:
                    expanded.append(concept)

        return list(dict.fromkeys(expanded))


if __name__ == "__main__":

    expander = QueryExpander()

    entities = [
        "Parallel Computing",
        "Shared Memory",
        "Message Passing"
    ]

    expanded = expander.expand(entities)

    print("Original entities:", entities)
    print("Expanded entities:", expanded)
    print("Original count:", len(entities))
    print("Expanded count:", len(expanded))
    