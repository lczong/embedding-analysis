"""GPFS T017. Execute from worktree root with PYTHONPATH=src."""
import sys
from embedding_analysis.experiments.discovery_benchmark.prepare import prepare, CASES

if __name__ == "__main__":
    stage, task = sys.argv[1:3]
    case = CASES[int(task)]
    if stage == "prepare":
        prepare(*case)
    elif stage == "graphs":
        from embedding_analysis.experiments.discovery_benchmark.graph import graphs
        graphs(*case)
        if case == CASES[0]:
            from embedding_analysis.experiments.discovery_benchmark.graph import rumen_graph
            rumen_graph()
    elif stage == "rumen_graph":
        from embedding_analysis.experiments.discovery_benchmark.graph import rumen_graph
        rumen_graph()
    elif stage == "stress":
        from embedding_analysis.experiments.discovery_benchmark.stress import stress
        stress(*case)
    elif stage == "mixed":
        from embedding_analysis.experiments.discovery_benchmark.mixed import mixed, Scorer
        s = Scorer(*case)
        mixed(s)
        if case == CASES[0]:
            from embedding_analysis.experiments.discovery_benchmark.rumen import audit
            audit(s)
    elif stage == "summary":
        from embedding_analysis.experiments.discovery_benchmark.summary import collect
        from embedding_analysis.experiments.discovery_benchmark.figures import draw
        draw(collect())
        from embedding_analysis.experiments.discovery_benchmark.verify import check
        check()
    elif stage == "package":
        from embedding_analysis.experiments.discovery_benchmark.package import package
        package()
    else:
        raise ValueError(stage)
