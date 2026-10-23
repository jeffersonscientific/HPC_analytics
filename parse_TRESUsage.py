#!/usr/bin/env python3
"""
Run sacct and consolidate output to one row per job.

- NodeList, State, JobName come from the job allocation row.
- TRESUsageInMax is the per-TRES maximum across all steps
  (.batch, .extern, .0, .1, ...).

Any arguments not listed below are passed straight through to sacct.

Examples:
    python3 sacct_consolidate.py -S 2026-10-01 -u $USER
    python3 sacct_consolidate.py -j 12345,12346 --columns
    python3 sacct_consolidate.py -S 2026-10-01 --skip-extern --delimiter ,
"""
import argparse
import csv
import subprocess
import sys

# JobName goes last so a '|' in a job name can't break parsing.
FIELDS = "JobID,State,NodeList,TRESUsageInMax,JobName"


def to_seconds(t):
    """Convert [D-]HH:MM:SS[.fff] / MM:SS[.fff] to seconds."""
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    secs = 0.0
    for part in t.split(":"):
        secs = secs * 60 + float(part)
    return days * 86400 + secs


def to_number(key, val):
    """Numeric value for comparing TRES entries."""
    if key == "cpu" or ":" in val:
        return to_seconds(val)
    try:
        return float(val)  # --noconvert gives plain bytes for mem/disk
    except ValueError:
        return float("-inf")


def parse_tres(s):
    """'cpu=00:01:02,mem=1234' -> {'cpu': '00:01:02', 'mem': '1234'}"""
    out = {}
    for item in s.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def run_sacct(extra_args):
    cmd = ["sacct", "--noconvert", "-P", "-n", "-o", FIELDS] + extra_args
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        sys.exit("error: sacct not found on PATH")
    except subprocess.CalledProcessError as e:
        sys.exit(f"error: sacct failed:\n{e.stderr.strip()}")
    return res.stdout.splitlines()


def consolidate(lines, skip_extern=False):
    jobs = {}  # dicts preserve insertion order -> same order as sacct
    for line in lines:
        if not line.strip():
            continue
        jid, state, nodes, tres, name = line.split("|", 4)
        base, _, step = jid.partition(".")
        if skip_extern and step == "extern":
            continue

        job = jobs.setdefault(base, {
            "JobID": base, "JobName": "", "State": "", "NodeList": "", "tres": {},
        })
        if not step:  # allocation row
            job.update(JobName=name, State=state, NodeList=nodes)

        for k, v in parse_tres(tres).items():
            cur = job["tres"].get(k)
            if cur is None or to_number(k, v) > to_number(k, cur):
                job["tres"][k] = v
    return list(jobs.values())


def write_output(jobs, delimiter, columns):
    w = csv.writer(sys.stdout, delimiter=delimiter, lineterminator="\n")
    base_cols = ["JobID", "JobName", "State", "NodeList"]

    if columns:
        # One column per TRES key, e.g. TRESMax_mem, TRESMax_cpu
        keys = sorted({k for j in jobs for k in j["tres"]})
        w.writerow(base_cols + [f"TRESMax_{k}" for k in keys])
        for j in jobs:
            w.writerow([j[c] for c in base_cols] + [j["tres"].get(k, "") for k in keys])
    else:
        w.writerow(base_cols + ["TRESUsageInMax"])
        for j in jobs:
            tres = ",".join(f"{k}={v}" for k, v in j["tres"].items())
            w.writerow([j[c] for c in base_cols] + [tres])


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,  # don't swallow sacct flags by prefix
    )
    p.add_argument("--skip-extern", action="store_true",
                   help="ignore .extern steps when computing maxima")
    p.add_argument("--columns", action="store_true",
                   help="split TRES into one column per resource")
    p.add_argument("--delimiter", default="|", help="output delimiter (default '|')")
    p.add_argument("--from-file", metavar="PATH",
                   help="read pre-captured sacct output ('-' for stdin) instead of running sacct; "
                        f"must be: sacct --noconvert -P -n -o {FIELDS}")
    args, sacct_args = p.parse_known_args()

    if args.from_file:
        f = sys.stdin if args.from_file == "-" else open(args.from_file)
        lines = f.read().splitlines()
    else:
        lines = run_sacct(sacct_args)

    write_output(consolidate(lines, args.skip_extern), args.delimiter, args.columns)


if __name__ == "__main__":
    main()