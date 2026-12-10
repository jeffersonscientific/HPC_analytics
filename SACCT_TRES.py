"""
Query sacct for TRESUsageIn{Min,Ave,Max,Tot} and consolidate to one row per job.

Per-job aggregation across steps (.batch, .extern, .0, .1, ...):
    Min -> minimum over steps
    Max -> maximum over steps
    Tot -> sum over steps
    Ave -> average over steps, weighted by each step's NTasks
           (i.e. the per-task average across the whole job)

Values are numeric: cpu (and any time-valued TRES) in seconds, mem/disk in
bytes (sacct is called with --noconvert), everything else as reported.

Example:
    from sacct_tres import SacctTRES

    q = SacctTRES("12345,12346", do_max=True)        # Tot is on by default
    q["12345"]["Max"]["mem"]                         # peak task RSS, bytes
    df = q.to_dataframe()                            # columns like Tot_cpu, Max_mem
    q.missing                                        # IDs sacct returned nothing for
"""
import subprocess
from collections.abc import Iterable


class SacctTRES:
    STATS = ("Min", "Ave", "Max", "Tot")
    BASE_FIELDS = ("JobID", "State", "NodeList", "NTasks")
    CHUNK = 500  # job IDs per sacct call, keeps the command line short

    def __init__(self, jobids, do_min=False, do_ave=False, do_max=False, do_tot=True,
                 skip_extern=False, extra_args=None, run=True):
        """
        jobids      : "123,456" or any list-like of IDs (ints, strs, numpy/pandas values)
        do_min/...  : which TRESUsageIn* fields to query and parse
        skip_extern : ignore .extern steps when aggregating
        extra_args  : extra sacct arguments, e.g. ["-S", "2026-01-01", "--cluster", "foo"]
        run         : query sacct immediately (set False to call .load(lines) yourself)
        """
        self.jobids = self._normalize_jobids(jobids)
        flags = {"Min": do_min, "Ave": do_ave, "Max": do_max, "Tot": do_tot}
        self.stats = [s for s in self.STATS if flags[s]]
        if not self.stats:
            raise ValueError("At least one of do_min, do_ave, do_max, do_tot must be True")
        self.skip_extern = skip_extern
        self.extra_args = list(extra_args or [])
        # JobName last so a '|' in a job name can't break parsing
        self.fields = [*self.BASE_FIELDS, *(f"TRESUsageIn{s}" for s in self.stats), "JobName"]

        self.steps = []  # one parsed dict per sacct row
        self.jobs = {}   # BaseJobID -> consolidated dict
        if run:
            self.load(self.query())

    # ------------------------------------------------------------------ input
    @staticmethod
    def _normalize_jobids(jobids):
        def clean(j):
            if isinstance(j, float) and j.is_integer():  # e.g. pandas float column
                j = int(j)
            return str(j).strip()

        if isinstance(jobids, (str, int)):
            items = str(jobids).split(",")
        elif isinstance(jobids, Iterable):
            items = list(jobids)
        else:
            raise TypeError(f"jobids must be a string or list-like, got {type(jobids).__name__}")

        ids = list(dict.fromkeys(c for c in map(clean, items) if c))  # dedupe, keep order
        if not ids:
            raise ValueError("No job IDs given")
        return ids

    # ------------------------------------------------------------------ query
    def query(self):
        """Run sacct and return its raw output lines."""
        lines = []
        for i in range(0, len(self.jobids), self.CHUNK):
            chunk = self.jobids[i:i + self.CHUNK]
            cmd = ["sacct", "--noconvert", "-P", "-n",
                   "-o", ",".join(self.fields),
                   "-j", ",".join(chunk), *self.extra_args]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            except FileNotFoundError as e:
                raise RuntimeError("sacct not found on PATH") from e
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"sacct failed: {e.stderr.strip()}") from e
            lines.extend(res.stdout.splitlines())
        return lines

    def load(self, lines):
        """Parse sacct output lines (in self.fields order) and consolidate."""
        self.steps = [self._parse_line(ln) for ln in lines if ln.strip()]
        self.jobs = self._consolidate(self.steps)
        return self

    # ---------------------------------------------------------------- parsing
    @staticmethod
    def _to_seconds(t):
        """[D-]HH:MM:SS[.fff] or MM:SS[.fff] -> seconds"""
        days = 0
        if "-" in t:
            d, t = t.split("-", 1)
            days = int(d)
        secs = 0.0
        for part in t.split(":"):
            secs = secs * 60 + float(part)
        return days * 86400 + secs

    @classmethod
    def _to_number(cls, key, val):
        if key == "cpu" or ":" in val:
            return cls._to_seconds(val)
        return float(val)

    @classmethod
    def _parse_tres(cls, s):
        """'cpu=00:01:02,mem=1234' -> {'cpu': 62.0, 'mem': 1234.0}"""
        out = {}
        for item in s.split(","):
            if "=" not in item:
                continue
            k, v = item.split("=", 1)
            try:
                out[k] = cls._to_number(k, v)
            except ValueError:
                pass  # skip anything non-numeric
        return out

    def _parse_line(self, line):
        parts = line.split("|", len(self.fields) - 1)
        if len(parts) != len(self.fields):
            raise ValueError(f"Unexpected sacct line: {line!r}")
        rec = dict(zip(self.fields, parts))
        base, _, step = rec["JobID"].partition(".")
        out = {
            "JobID": rec["JobID"],
            "BaseJobID": base,
            "Step": step,  # "" for the allocation row
            "JobName": rec["JobName"],
            "State": rec["State"],
            "NodeList": rec["NodeList"],
            "NTasks": int(rec["NTasks"]) if rec["NTasks"].isdigit() else None,
        }
        for s in self.stats:
            out[s] = self._parse_tres(rec[f"TRESUsageIn{s}"])
        return out

    # ----------------------------------------------------------- aggregation
    def _consolidate(self, steps):
        jobs = {}
        ave_acc = {}  # base -> {key: [weighted_sum, weight]}

        for st in steps:
            base = st["BaseJobID"]
            job = jobs.setdefault(base, {
                "JobID": base, "JobName": "", "State": "", "NodeList": "",
                "NSteps": 0, **{s: {} for s in self.stats},
            })

            if not st["Step"]:  # allocation row: metadata only, no TRESUsageIn*
                job.update(JobName=st["JobName"], State=st["State"], NodeList=st["NodeList"])
                continue
            if self.skip_extern and st["Step"] == "extern":
                continue

            job["NSteps"] += 1
            for k, v in st.get("Min", {}).items():
                job["Min"][k] = min(job["Min"].get(k, v), v)
            for k, v in st.get("Max", {}).items():
                job["Max"][k] = max(job["Max"].get(k, v), v)
            for k, v in st.get("Tot", {}).items():
                job["Tot"][k] = job["Tot"].get(k, 0.0) + v
            if "Ave" in st:
                w = st["NTasks"] or 1
                acc = ave_acc.setdefault(base, {})
                for k, v in st["Ave"].items():
                    a = acc.setdefault(k, [0.0, 0])
                    a[0] += v * w
                    a[1] += w

        for base, acc in ave_acc.items():
            jobs[base]["Ave"] = {k: s / w for k, (s, w) in acc.items()}
        return jobs

    # ----------------------------------------------------------------- output
    def to_records(self):
        """One flat dict per job, TRES columns named like 'Tot_cpu', 'Max_mem'."""
        recs = []
        for job in self.jobs.values():
            rec = {k: job[k] for k in ("JobID", "JobName", "State", "NodeList", "NSteps")}
            for s in self.stats:
                for k, v in job[s].items():
                    rec[f"{s}_{k}"] = v
            recs.append(rec)
        return recs

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.to_records()).set_index("JobID")

    def steps_dataframe(self):
        """Per-step (unconsolidated) data, useful for checking the aggregation."""
        import pandas as pd
        rows = []
        for st in self.steps:
            row = {k: st[k] for k in ("JobID", "BaseJobID", "Step", "JobName",
                                      "State", "NodeList", "NTasks")}
            for s in self.stats:
                for k, v in st[s].items():
                    row[f"{s}_{k}"] = v
            rows.append(row)
        return pd.DataFrame(rows).set_index("JobID")

    @property
    def missing(self):
        """Requested IDs with no sacct records (array parent IDs match their tasks)."""
        found = set(self.jobs)
        return [j for j in self.jobids
                if j not in found and not any(f.startswith(j + "_") for f in found)]

    # -------------------------------------------------------------- dunder
    def __getitem__(self, jobid):
        return self.jobs[str(jobid)]

    def __iter__(self):
        return iter(self.jobs.values())

    def __len__(self):
        return len(self.jobs)

    def __repr__(self):
        return (f"SacctTRES({len(self.jobids)} requested, {len(self.jobs)} found, "
                f"stats={self.stats})")