"""Research workloads, registered into eval/workloads.py's tables at import.

Nothing in eval/workloads.py is edited: the loaders are the original
``load_movie_selectivity`` and ``load_pipe_filter_join``; this module only
adds new names to the dictionaries they read (``SELECTIVITIES``,
``PIPE_FILTER_JOIN``) and to ``WORKLOADS``.

Added (Session 1 cardinality sensitivity, target selectivity 5/20/50/80/95%):

- ``rsel05``, ``rsel20``, ``rsel50``, ``rsel80``, ``rsel95``: SemBench movie
  "clearly positive" filter, 400 rows, that share truly positive (same seed
  and sampling as movie_sel*). ``rsel50`` equals ``movie_sel50`` by
  construction.
- ``rpipe_s05`` ... ``rpipe_s95``: filter (that selectivity) -> join with 32
  Ant-Man reviews ("opposite sentiment"), 100 left rows by default, the shape
  of the existing pipe_filter_join_s*.

Added later (3-stage pipelines on the same data and model):

- ``r3pipe_s20``, ``r3pipe_s50``, ``r3pipe_s80``: filter -> join -> filter.
  Left rows and the first filter are exactly ``rpipe_s*``'s (100 rows,
  "clearly positive"); the right rows are ``rpipe_s*``'s 32 Ant-Man reviews
  (17 positive). The join keeps same-sentiment pairs and the last filter
  keeps pairs where both reviews are clearly positive; both prompts are the
  existing join -> filter ones (``MOVIE_SAME_INSTRUCTION``,
  ``MOVIE_BOTH_POSITIVE_INSTRUCTION``). Gold output: left positive x right
  positive. With a perfect model the last filter passes every pair it gets,
  so it acts as a check stage that removes upstream errors.
- ``r3pipe_fjm_s20``, ``r3pipe_fjm_s50``, ``r3pipe_fjm_s80``: filter -> join ->
  map. The same filter and join as ``r3pipe_s*`` (same data and prompts); the
  last stage is the existing map prompt (``MOVIE_REASON_INSTRUCTION``) run on
  every pair the join keeps. Gold pairs reaching the output are the same as
  ``r3pipe_s*``'s (left positive x right positive); the map text has no labels.

Target selectivity is a label share; achieved selectivity (rows the LLM
actually passes) is measured per arm and reported separately.
"""

from vllm.kalypso.benchmark.eval import workloads as W

RESEARCH_SELECTIVITIES = {"rsel05": 0.05, "rsel20": 0.20, "rsel50": 0.50,
                          "rsel80": 0.80, "rsel95": 0.95}
RESEARCH_PIPELINES = {f"rpipe_s{name[-2:]}": name for name in RESEARCH_SELECTIVITIES}


RESEARCH_PIPELINES3 = {f"r3pipe_s{s}": f"rsel{s}" for s in ("20", "50", "80")}


def load_r3pipe(name: str, n: int | None = None) -> W.Workload:
    """Filter -> join -> filter (see the module docstring)."""
    n_left = W.PIPELINE_LEFT_ROWS if n is None else n
    base = W.load_pipe_filter_join(f"rpipe_s{name[-2:]}", n_left)
    right = W._movie_reviews(name, "ant_man_and_the_wasp_quantumania", W.PIPELINE_RIGHT_ROWS)
    right_pos = {j for j, rec in enumerate(right) if W._positive(rec)}
    left_pos = set(W.load_movie_selectivity(RESEARCH_PIPELINES3[name], n_left).positives)
    return W.Workload(
        name=name, kind=W.JOIN, data_path=base.data_path, right_path=base.right_path,
        instruction=W.MOVIE_BOTH_POSITIVE_INSTRUCTION,
        rows=base.rows, right_rows=base.right_rows,
        positives=frozenset((i, j) for i in left_pos for j in right_pos),
        stages=({"op": W.FILTER, "instruction": W.MOVIE_POSITIVE_INSTRUCTION},
                {"op": W.JOIN, "instruction": W.MOVIE_SAME_INSTRUCTION},
                {"op": W.FILTER, "instruction": W.MOVIE_BOTH_POSITIVE_INSTRUCTION}),
        stage_selectivity=(len(left_pos) / len(base.rows),
                           len(right_pos) / len(base.right_rows), 1.0),
    )


RESEARCH_PIPELINES3_FJM = {f"r3pipe_fjm_s{s}": f"r3pipe_s{s}" for s in ("20", "50", "80")}


def load_pipe_filter_join_map(name: str, n: int | None = None) -> W.Workload:
    """Filter -> join -> map: ``r3pipe_s*`` with its last filter swapped for a map."""
    three = load_r3pipe(RESEARCH_PIPELINES3_FJM[name], n)
    n_left = W.PIPELINE_LEFT_ROWS if n is None else n
    base = W.load_pipe_filter_join(f"rpipe_s{name[-2:]}", n_left)
    return W.Workload(
        name=name, kind=W.MAP, data_path=base.data_path, right_path=base.right_path,
        instruction=W.MOVIE_REASON_INSTRUCTION,
        rows=base.rows, right_rows=base.right_rows,
        positives=three.positives,
        stages=({"op": W.FILTER, "instruction": W.MOVIE_POSITIVE_INSTRUCTION},
                {"op": W.JOIN, "instruction": W.MOVIE_SAME_INSTRUCTION},
                {"op": W.MAP, "instruction": W.MOVIE_REASON_INSTRUCTION}),
        stage_selectivity=three.stage_selectivity[:2] + (1.0,),
    )


def register() -> list[str]:
    W.SELECTIVITIES.update(RESEARCH_SELECTIVITIES)
    W.PIPE_FILTER_JOIN.update(RESEARCH_PIPELINES)
    for name in RESEARCH_SELECTIVITIES:
        W.WORKLOADS[name] = (lambda n=None, name=name: W.load_movie_selectivity(name, n))
    for name in RESEARCH_PIPELINES:
        W.WORKLOADS[name] = (lambda n=None, name=name: W.load_pipe_filter_join(name, n))
    for name in RESEARCH_PIPELINES3:
        W.WORKLOADS[name] = (lambda n=None, name=name: load_r3pipe(name, n))
    for name in RESEARCH_PIPELINES3_FJM:
        W.WORKLOADS[name] = (lambda n=None, name=name: load_pipe_filter_join_map(name, n))
    return sorted([*RESEARCH_SELECTIVITIES, *RESEARCH_PIPELINES, *RESEARCH_PIPELINES3,
                   *RESEARCH_PIPELINES3_FJM])


NAMES = register()
