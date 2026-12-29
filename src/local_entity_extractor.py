"""
Local Domain-Specific Entity Extractor
For Parallel and Distributed Computing Education.

Uses rule-based extraction, regex matching,
alias normalization and duplicate elimination.
"""

import re
import logging
import unicodedata
from typing import List, Dict

logger = logging.getLogger(__name__)


class LocalEntityExtractor:

    def __init__(self):

        self.entity_dictionary = {

            "CONCEPT": [
                "Parallel Computing",
                "Distributed Computing",
                "Parallel Processing",
                "Concurrency",
                "Parallelism",
                "Synchronization",
                "Load Balancing",
                "Scalability",
                "Fault Tolerance",
                "Shared Memory",
                "Distributed Memory",
                "Message Passing",
                "Data Parallelism",
                "Task Parallelism",
                "Pipeline Parallelism",
                "Mutual Exclusion",
                "Race Condition",
                "Deadlock",
                "Starvation",
                "Critical Section",
                "Thread",
                "Multithreading",
                "Multiprocessing",
                "Speedup",
                "Efficiency",
                "Latency",
                "Bandwidth",
                "Throughput",
                "Cache Coherence",
                "Memory Consistency",
                "Amdahl's Law",
                "Gustafson's Law",
                "Strong Scaling",
                "Weak Scaling",
                "Granularity",
                "Data Dependency",
                "Domain Decomposition",
                "Interprocess Communication",
                "Resource Allocation",
                "Task Scheduling",
                "Work Stealing",
                "Barrier Synchronization",
                "Semaphore",
                "Mutex",
                "Atomic Operation",
                "Reduction",
                "Broadcast",
                "Scatter",
                "Gather",
                "Replication",
                "Partitioning",
                "Virtualization",
                "Cloud Computing"
            ],

            "TECHNOLOGY": [
                "CPU",
                "GPU",
                "FPGA",
                "CUDA",
                "OpenCL",
                "Multicore Processor",
                "Multiprocessor",
                "Cache Memory",
                "Main Memory",
                "SIMD",
                "MIMD",
                "SISD",
                "MISD",
                "NUMA",
                "Vector Processor",
                "Hyperthreading"
            ],

            "FRAMEWORK": [
                "OpenMP",
                "MPI",
                "MapReduce",
                "Apache Hadoop",
                "Apache Spark",
                "Pthreads",
                "TensorFlow",
                "PyTorch"
            ],

            "ALGORITHM": [
                "Merge Sort",
                "Quick Sort",
                "Bubble Sort",
                "Bitonic Sort",
                "Parallel Sorting",
                "Matrix Multiplication",
                "Binary Search",
                "Breadth First Search",
                "Depth First Search",
                "Dijkstra's Algorithm",
                "Divide and Conquer",
                "Prefix Sum",
                "Parallel Reduction",
                "Round Robin",
                "Producer Consumer",
                "Dining Philosophers"
            ],

            "PROTOCOL": [
                "TCP",
                "UDP",
                "HTTP",
                "HTTPS",
                "TCP/IP",
                "Remote Procedure Call",
                "Two Phase Commit",
                "Ethernet"
            ],

            "SYSTEM": [
                "Distributed System",
                "Operating System",
                "Computer Cluster",
                "Supercomputer",
                "Cluster Computing",
                "Grid Computing",
                "High Performance Computing",
                "Distributed File System",
                "Shared Memory System",
                "Distributed Database",
                "Client Server Architecture"
            ]
        }

        # Normalize alternate names
        self.aliases = {
            "Message Passing Interface": "MPI",
            "Open Multi Processing": "OpenMP",
            "Graphics Processing Unit": "GPU",
            "Central Processing Unit": "CPU",
            "High Performance Computing": "High Performance Computing",
            "HPC": "High Performance Computing",
            "BFS": "Breadth First Search",
            "DFS": "Depth First Search",
            "RPC": "Remote Procedure Call",
            "IPC": "Interprocess Communication",
            "POSIX Threads": "Pthreads",
            "Hadoop": "Apache Hadoop",
            "Spark": "Apache Spark",
            "Quicksort": "Quick Sort",
            "Mergesort": "Merge Sort",
            "Multi Threading": "Multithreading",
            "Multi Processing": "Multiprocessing",
            "Multi Core Processor": "Multicore Processor",
            "Non Uniform Memory Access": "NUMA",
            "Single Instruction Multiple Data": "SIMD",
            "Multiple Instruction Multiple Data": "MIMD"
        }
        # Extended PDC domain vocabulary
        self.entity_dictionary["CONCEPT"].extend([
            "Partial Sum",
            "Associative Law",
            "Checkpointing",
            "Checkpoint",
            "Fault Recovery",
            "Mean Time Between Failures",
            "Recovery Time",
            "Execution Time",
            "Communication Overhead",
            "Computational Complexity",
            "Time Complexity",
            "Space Complexity",
            "Loop Order",
            "Loop Optimization",
            "Loop Interchange",
            "Information Graph",
            "Graph Coloring",
            "Directed Graph",
            "Undirected Graph",
            "Graph Traversal",
            "Adjacency Matrix",
            "Critical Path",
            "State Transition",
            "Finite State Machine",
            "Timeout",
            "Grid Scheduling",
            "Makespan",
            "NP-Hard",
            "Combinatorial Optimization",
            "Traveling Salesman Problem",
            "Vehicle Routing Problem",
            "Memory Management",
            "Memory Allocation",
            "Global Memory",
            "Local Memory",
            "Device Memory",
            "Memory Hierarchy",
            "Memory Bandwidth",
            "Data Locality",
            "Cache Miss",
            "Cache Hit",
            "Power Consumption",
            "Energy Efficiency",
            "Leakage Current",
            "Sleep State",
            "Dynamic Voltage Scaling",
            "Frequency Scaling",
            "Resource Management"
        ])

        self.entity_dictionary["ALGORITHM"].extend([
            "Pairwise Summation",
            "Ant Colony Optimization",
            "Balanced Ant Colony Optimization",
            "Genetic Algorithm",
            "Particle Swarm Optimization",
            "Dynamic Programming",
            "Greedy Algorithm",
            "Backtracking",
            "Branch and Bound",
            "Parallel Prefix Sum",
            "Gaussian Elimination",
            "Monte Carlo",
            "Fast Fourier Transform"
        ])

        self.entity_dictionary["TECHNOLOGY"].extend([
            "DRAM",
            "SRAM",
            "RAM",
            "DDR",
            "PCI Express",
            "cudaMalloc",
            "cudaFree",
            "cudaMemcpy",
            "cudaDeviceSynchronize",
            "CUDA Kernel",
            "Thread Block",
            "Warp",
            "Streaming Multiprocessor",
            "Memory Controller",
            "Network Interface Card"
        ])

        self.aliases.update({
            "MTBF": "Mean Time Between Failures",
            "ACO": "Ant Colony Optimization",
            "BACO": "Balanced Ant Colony Optimization",
            "FFT": "Fast Fourier Transform",
            "PSO": "Particle Swarm Optimization",
            "FSM": "Finite State Machine",
            "PCIe": "PCI Express",
            "NIC": "Network Interface Card",
            "Travelling Salesman Problem":
                "Traveling Salesman Problem"
        })
        self.patterns = []

        # Prepare matching patterns once
        for entity_type, entities in self.entity_dictionary.items():

            for entity in entities:

                names = [entity]

                names.extend(
                    alias
                    for alias, canonical in self.aliases.items()
                    if canonical == entity
                )

                expressions = []

                for name in names:

                    expression = re.escape(name)
                    expression = expression.replace(
                        r"\ ", r"[\s\-]+"
                    )

                    expressions.append(expression)

                pattern = (
                    r"(?<!\w)(?:"
                    + "|".join(expressions)
                    + r")(?:s)?(?!\w)"
                )

                self.patterns.append(
                    (
                        entity,
                        entity_type,
                        re.compile(pattern, re.IGNORECASE)
                    )
                )

        logger.info("Local entity extractor initialized")

    def extract_entities(
        self,
        text: str
    ) -> List[Dict[str, str]]:

        if not text or not text.strip():
            return []

        # Normalize extracted PDF text
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("’", "'")
        text = re.sub(r"\s+", " ", text)

        extracted_entities = []
        seen = set()

        for entity, entity_type, pattern in self.patterns:

            match = pattern.search(text)

            if match and entity not in seen:

                seen.add(entity)

                extracted_entities.append({
                    "name": entity,
                    "type": entity_type,
                    "description": (
                        f"{entity} is a {entity_type.lower()} "
                        "identified in the computing curriculum."
                    )
                })

        return extracted_entities

    def batch_extract_entities(
        self,
        texts: List[str]
    ) -> List[List[Dict[str, str]]]:

        return [
            self.extract_entities(text)
            for text in texts
        ]


if __name__ == "__main__":

    extractor = LocalEntityExtractor()

    sample_text = """
    Parallel computing uses multiple CPU and GPU cores.
    MPI enables message passing in distributed systems.
    OpenMP supports shared memory parallelism.
    Synchronization prevents race conditions.
    CUDA enables GPU programming.
    """

    results = extractor.extract_entities(sample_text)

    print("\n===== LOCAL ENTITY EXTRACTION =====\n")

    for entity in results:
        print(
            f"{entity['name']} --> {entity['type']}"
        )

    print("\nTotal entities:", len(results))