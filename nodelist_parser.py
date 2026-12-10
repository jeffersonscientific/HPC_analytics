"""
# TODO: Maybe the better thing is to add my unique=True/False option to expand_string() and drop this
in place over the original. Both are Claude generated.


slurm_nodelist.py

Parse/expand SLURM (sacct/sinfo/squeue) compressed hostlist strings, e.g.:

    sh03-05n[52,55,58,62,72]
    sh03-05n[52-55,58,62-64]
    sh01-06n[50,52],sh02-01n05
    node[001-003]
    gpu-common01

into a flat list of individual node names, with zero-padding preserved
(e.g. "007" stays "007", not "7").

No external dependencies (works without the `hostlist` / `python-hostlist`
package). Handles:
  - comma-separated groups at the top level ("nodeA[1,2],nodeB[3-4]")
  - bracketed comma lists and ranges ("[1,3,5]", "[1-5]", "[1-3,7,10-12]")
  - multiple bracket groups within one name ("rack[1-2]sw[1-4]" -> 8 names)
  - plain (non-bracketed) single node names
  - zero-padding, preserved per the width of each range's start value

Also includes the inverse operation, compress_nodelist(), which takes a
collection of individual node names and re-compresses them into SLURM's
standard bracketed hostlist form.

Usage as a library:

    from slurm_nodelist import expand_nodelist, compress_nodelist

    >>> expand_nodelist("sh03-05n[52,55,58,62,72]")
    ['sh03-05n52', 'sh03-05n55', 'sh03-05n58', 'sh03-05n62', 'sh03-05n72']

    >>> expand_nodelist("node[001-003]")
    ['node001', 'node002', 'node003']

    >>> compress_nodelist(['sh03-05n52', 'sh03-05n55', 'sh03-05n58',
    ...                     'sh03-05n62', 'sh03-05n72'])
    'sh03-05n[52,55,58,62,72]'

Usage as a CLI:

    python3 slurm_nodelist.py "sh03-05n[52,55,58,62,72]"
    echo "sh03-05n[52,55,58,62,72]" | python3 slurm_nodelist.py
    python3 slurm_nodelist.py --count "sh03-05n[52,55,58,62,72]"   # just print the count
    python3 slurm_nodelist.py --compress sh03-05n52 sh03-05n55 sh03-05n58
"""

from __future__ import annotations

import itertools
import os
import re
import subprocess
import sys
from collections import defaultdict
from typing import Iterable, List


def _split_top_level(s: str, sep: str = ",") -> List[str]:
    """Split ``s`` on ``sep``, but only at bracket depth 0.

    "sh01-06n[50,52],sh02-01n05" -> ["sh01-06n[50,52]", "sh02-01n05"]
    """
    if isinstance(s, bytes):
        s = s.decode()
    #
    parts = []
    depth = 0
    current = []
    for ch in s:
        if ch == "[":
            depth += 1
            current.append(ch)
        elif ch == "]":
            depth -= 1
            current.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current:
        #parts.append("".join(str(current) ))
        parts.append("".join(current ))
    return [p for p in parts if p != ""]


def _expand_bracket_expr(expr: str) -> List[str]:
    """Expand the inside of one "[...]" group into a list of strings.

    "52,55,58" -> ["52", "55", "58"]
    "52-55"    -> ["52", "53", "54", "55"]
    "001-003"  -> ["001", "002", "003"]   (zero-padding preserved)
    """
    values: List[str] = []
    for piece in expr.split(","):
        piece = piece.strip()
        if not piece:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", piece)
        if m:
            start_s, end_s = m.groups()
            width = max(len(start_s), len(end_s))
            start, end = int(start_s), int(end_s)
            if end < start:
                # Malformed/reversed range; keep as a literal rather than crash.
                values.append(piece)
                continue
            for n in range(start, end + 1):
                values.append(str(n).zfill(width))
        else:
            # A bare number (or non-numeric token) - keep as-is.
            values.append(piece)
    return values


def _tokenize(segment: str) -> List[str]:
    """Split one segment into literal and bracketed tokens, in order.

    "sh03-05n[52,55]" -> ["sh03-05n", "[52,55]"]
    "rack[1-2]sw[1-4]" -> ["rack", "[1-2]", "sw", "[1-4]"]
    """
    return re.findall(r"\[[^\[\]]*\]|[^\[\]]+", segment)


def expand_nodelist(nodelist: str) -> List[str]:
    """Expand a SLURM compressed hostlist string into individual node names.

    Returns node names in the order SLURM would list them (bracket groups
    expand in order; a plain string with no brackets is returned as a
    single-element list).
    """
    if nodelist is None:
        return []

    nodelist = nodelist.strip()
    if not nodelist or nodelist.lower() in ("none", "none assigned", "none_assigned", "n/a"):
        return []

    nodes: List[str] = []
    for segment in _split_top_level(nodelist):
        tokens = _tokenize(segment)
        choices = []
        for tok in tokens:
            if tok.startswith("[") and tok.endswith("]"):
                choices.append(_expand_bracket_expr(tok[1:-1]))
            else:
                choices.append([tok])
        for combo in itertools.product(*choices):
            nodes.append("".join(combo))
    
    #print('*** ** : ', nodes)
    #print('** **  : ', [n for n in nodes if not (n is None or n.lower()=='none_assigned'])
    #return [n for n in nodes if not (n is None or n.lower()=='none_assigned']
    return nodes


def count_nodes(nodelist: str) -> int:
    """Convenience wrapper: number of individual nodes in a nodelist string."""
    return len(expand_nodelist(nodelist))

def expand_nodelist_column(nodelists: Iterable[str], unique=False) -> List[List[str]]:
    """Vectorized-ish helper for a column of NodeList strings (e.g. from a
    SLURM sacct structured array's ``NodeList`` field): returns a list of
    per-row expanded node lists, same order as the input.

        node_lists = expand_nodelist_column(jobs_summary['NodeList'])
        n_nodes = np.array([len(x) for x in node_lists])
    """
    enl = [expand_nodelist(nl) for nl in nodelists]
    if unique:
        return list(set(itertools.chain.from_iterable(enl)))
    else:
        return enl

_TRAILING_NUM_RE = re.compile(r"^(.*?)(\d+)$")
#

def compress_nodelist(node_names: Iterable[str]) -> str:
    """Inverse of :func:`expand_nodelist`: compress a collection of individual
    node names into SLURM's standard bracketed hostlist form.

        >>> compress_nodelist(['sh03-05n52', 'sh03-05n55', 'sh03-05n58',
        ...                     'sh03-05n62', 'sh03-05n72'])
        'sh03-05n[52,55,58,62,72]'

        >>> compress_nodelist(['node001', 'node002', 'node003'])
        'node[001-003]'

    How it works: each node name is split into a non-numeric prefix and its
    trailing numeric suffix (e.g. "sh03-05n52" -> prefix "sh03-05n", number
    52, width 2). Names are grouped by (prefix, width) - width matters
    because SLURM only merges numbers that share the same zero-padding into
    one bracket group. Within each group, consecutive integers collapse into
    "start-end" ranges; isolated numbers are left as single entries. A group
    with only one node is emitted without brackets at all.

    Node names with no trailing digits (e.g. "login") are passed through
    unchanged. Duplicate names are de-duplicated. Groups are emitted sorted
    by (prefix, width) for deterministic output, which may differ in order
    from whatever SLURM itself would print but expands back to the same set
    of nodes.

    Limitation: this only compresses the *trailing* numeric run in each
    name, which covers the overwhelming majority of real sacct/sinfo
    NodeList output (e.g. "sh03-05n[52,55,58]"). Names with more than one
    independent bracket group (like "rack[1-2]sw[1-4]") won't be
    re-factored back into that compact multi-bracket form - each distinct
    non-trailing prefix combination is instead compressed on its own (e.g.
    "rack1sw[1-4],rack2sw[1-4]"), which is still a correct, valid expansion
    of the same node set, just not maximally compact.
    """
    groups = defaultdict(set)  # (prefix, width) -> set of int values
    order: List[tuple] = []    # first-seen (prefix, width) keys
    no_number: List[str] = []  # names with no trailing digits
    seen_no_number = set()

    for name in node_names:
        m = _TRAILING_NUM_RE.match(name)
        if not m:
            if name not in seen_no_number:
                seen_no_number.add(name)
                no_number.append(name)
            continue
        prefix, digits = m.groups()
        key = (prefix, len(digits))
        if key not in groups:
            order.append(key)
        groups[key].add(int(digits))

    segments = []
    for prefix, width in sorted(order):
        nums = sorted(groups[(prefix, width)])

        # Collapse consecutive runs into (start, end) ranges.
        ranges = []
        i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            ranges.append((nums[i], nums[j]))
            i = j + 1

        if len(nums) == 1:
            # Single node in this group - no brackets needed.
            segments.append(f"{prefix}{str(nums[0]).zfill(width)}")
            continue

        parts = []
        for start, end in ranges:
            if start == end:
                parts.append(str(start).zfill(width))
            else:
                parts.append(f"{str(start).zfill(width)}-{str(end).zfill(width)}")
        segments.append(f"{prefix}[{','.join(parts)}]")

    segments.extend(sorted(no_number))
    return ",".join(segments)


def _clean_jobids(jobIDs) -> List[str]:
    """jobIDs as a list of non-empty str, from a list or comma-separated string of str or bytes."""
    if isinstance(jobIDs, bytes):
        jobIDs = jobIDs.decode()
    if isinstance(jobIDs, str):
        jobIDs = jobIDs.replace(" ", "").split(",")
    jobIDs = [j.decode() if isinstance(j, bytes) else str(j) for j in jobIDs]
    return [j for j in jobIDs if j]


def _sacct_nodelists(jobIDs: List[str], verbose: bool = False) -> set:
    """Unique node names for one chunk of jobIDs; halve the chunk and retry if sacct fails."""
    sacct_cmd = ["sacct", "--allusers", "-X", "-n", "-P", "--format=NodeList", f"--jobs={','.join(jobIDs)}"]
    res = subprocess.run(sacct_cmd, capture_output=True, text=True)
    if res.returncode == 0:
        return set(expand_nodelist_column(res.stdout.splitlines(), unique=True))
    if len(jobIDs) == 1:
        raise RuntimeError(f"sacct failed for job {jobIDs[0]} [{res.returncode}]: {res.stderr.strip()}")
    if verbose:
        print(f"** sacct failed for {len(jobIDs)} jobIDs; retrying in halves: {res.stderr.strip().splitlines()[-1]}")
    m = len(jobIDs) // 2
    return _sacct_nodelists(jobIDs[:m], verbose=verbose) | _sacct_nodelists(jobIDs[m:], verbose=verbose)


def jobids_to_nodes(jobIDs, chunk_size: int = 100, verbose: bool = False) -> List[str]:
    """Sorted list of unique node names used by a collection of jobs.

    Queries sacct for the NodeList of each job allocation (``-X``; the
    allocation's NodeList includes every node its steps ran on), then
    expands them with expand_nodelist().

    jobIDs: list or comma-separated string of jobIDs (str or bytes), e.g.
        ['51040074_0', '51080235']. An array parent jobID ('51040074')
        returns the nodes of all of its tasks. Jobs that never got nodes
        (e.g. cancelled while pending) add nothing.
    chunk_size: jobIDs per sacct call. If slurmdbd rejects a chunk
        (DBD_GET_JOBS_COND failure; seen with 1000 array-task IDs), the
        chunk is split in half and retried.

        >>> jobids_to_nodes(jobs_summary['JobID'][jobs_summary['NGPUs'] > 0])
        ['sh03-12n07', 'sh04-12n29', ...]
    """
    jobIDs = _clean_jobids(jobIDs)
    #
    if verbose:
        print(f'*** DEBUG: getting unique nodelilst for {len(jobIDs)}.')

    nodes = set()
    for k in range(0, len(jobIDs), chunk_size):
        nodes.update(_sacct_nodelists(jobIDs[k:k + chunk_size], verbose=verbose))
        if verbose:
            print(f"** jobids_to_nodes: {min(k + chunk_size, len(jobIDs))}/{len(jobIDs)} jobs, {len(nodes)} nodes")
    return sorted(nodes)


def jobids_to_nodes_parallel(jobIDs, n_workers: int = None, chunk_size: int = 100, pool_type: str = "local",
                             verbose: bool = False) -> List[str]:
    """Parallel jobids_to_nodes(): the sacct chunks are queried by a pool of workers.

    n_workers: number of worker processes; default $SLURM_CPUS_PER_TASK
        (or 1). For pool_type='mpi', the default is None (let mpi4py
        decide; under `python -m mpi4py.futures` the workers are the other
        MPI ranks). Each worker runs its own sacct, so keep this modest
        (e.g. <= 8): every call is a query to the shared Slurm database.
    chunk_size: jobIDs per sacct call (see jobids_to_nodes()).
    pool_type: 'local' -> concurrent.futures.ProcessPoolExecutor (one node);
        'mpi' -> mpi4py.futures.MPIPoolExecutor. Run MPI as, e.g.,
            srun --export=ALL -n 5 python -m mpi4py.futures my_script.py
        with my_script.py's main code under if __name__ == '__main__':
    """
    if pool_type not in ("local", "mpi"):
        raise ValueError(f"pool_type must be 'local' or 'mpi', not {pool_type}")
    if n_workers is None and pool_type == "local":
        n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    jobIDs = _clean_jobids(jobIDs)
    chunks = [jobIDs[k:k + chunk_size] for k in range(0, len(jobIDs), chunk_size)]
    if len(chunks) <= 1 or (pool_type == "local" and n_workers <= 1):
        return jobids_to_nodes(jobIDs, chunk_size=chunk_size, verbose=verbose)

    if pool_type == "mpi":
        from mpi4py.futures import MPIPoolExecutor as Executor
    else:
        from concurrent.futures import ProcessPoolExecutor as Executor

    nodes = set()
    with Executor(max_workers=n_workers) as pool:
        for k, chunk_nodes in enumerate(pool.map(_sacct_nodelists, chunks), start=1):
            nodes |= chunk_nodes
            if verbose:
                print(f"** jobids_to_nodes_parallel: chunk {k}/{len(chunks)}, {len(nodes)} nodes")
    return sorted(nodes)


def _main(argv: List[str]) -> int:
    want_count = "--count" in argv
    want_compress = "--compress" in argv
    args = [a for a in argv if a not in ("--count", "--compress")]

    if want_compress:
        node_names = args if args else [line.rstrip("\n") for line in sys.stdin if line.strip()]
        print(compress_nodelist(node_names))
        return 0

    if args:
        raw_inputs = args
    else:
        raw_inputs = [line.rstrip("\n") for line in sys.stdin if line.strip()]

    for raw in raw_inputs:
        nodes = expand_nodelist(raw)
        if want_count:
            print(len(nodes))
        else:
            for n in nodes:
                print(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))