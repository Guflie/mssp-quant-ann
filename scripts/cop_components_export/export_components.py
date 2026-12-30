"""Store the main sub-problems left by the first step of the COP decomposition of slot datasets.

First step, as in scripts/visualization/cop_qubo_components.py (results/02.B_CSP_pipeline.ipynb,
sections 3-4): build the COP (one variable per satellite, its domain the satellite's candidate
slots), apply the exact dominance_reduction, split into connected components
(src/CSP_decomposition.py). The components with at least --min-satellites satellites (default 2)
are the main sub-problems; a satellite isolated from the rest simply takes its heaviest slot, so
those trivial components are only counted in the summary.

Only what survives is stored, so that each main component can be rebuilt on its own (as a CSP with
build_csp, then as a QUBO with csp_to_qubo, see rebuild_components) without the slot CSV. Files,
in <out-dir>/slots_g<stations>_strat_seed<seed>/, a name read from the slot CSV's file name, so it
does not depend on where the CSV is (CSVs named without _s_g_deg_seed use their folder's name):
    <stem>_slots.csv.gz       surviving slots of the main components: every column of the slot
                              CSV (copied as text, so times and weights are exact), plus component
    <stem>_conflicts.csv.gz   conflicting slot pairs between different satellites of a component:
                              component, slot_a, slot_b (slot_ids, slot_a < slot_b, each pair once)
    <stem>_components.csv     one row per main component: satellites, slots, constraints (satellite
                              pairs with a conflict), conflict_pairs, avg_domain, max_domain
    <stem>_summary.csv        one row for the instance: satellites, stations, elevation, slots
                              before / removed by dominance, constraints before / after dominance,
                              components, singletons, main components, largest component, ...
component is the rank of the component in split_connected_components (largest first in slots,
counted over all the components, trivial ones included), as component_id in cop_qubo_components.py.
Conflicts depend only on the two slots (same antenna, overlap or gap below the reconfiguration
time), so the CSP rebuilt from a component's slots has exactly the component's conflicts; the
conflicts file is stored anyway, so a model can read the graph without recomputing it.

Every file is written under a temporary name and renamed; the summary is renamed last and marks the
instance as done: instances whose summary exists are skipped (--overwrite redoes them).
With --verify the files are read back and each component is rebuilt and compared with the one in
memory (satellites, domains, conflict pairs, domain-wall QUBO).

The input is the path of one or more slot CSVs. --collect gathers all the exported instances of
--out-dir into all_instances_summary.csv (one row per instance) and all_components.csv (one row per
main component, with its instance).

Example:
    .venv/Scripts/python.exe scripts/cop_components_export/export_components.py data/test/slots_s500_g50.csv
    .venv/Scripts/python.exe scripts/cop_components_export/export_components.py \
        data/exp_datasets/slots/*_seed56229281.csv --out-dir data/exp_datasets/components --verify
    .venv/Scripts/python.exe scripts/cop_components_export/export_components.py --collect
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "visualization"))
from CSP import CSP  # noqa: E402
from CSP_decomposition import dominance_reduction, split_connected_components  # noqa: E402
from cop_conflict_graph import COLUMNS, build_csp  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "exp_datasets" / "components"
NAME_PATTERN = re.compile(r"_s(\d+)_g(\d+)_deg(\d+)_seed(\d+)$")
SUFFIXES = ("_slots.csv.gz", "_conflicts.csv.gz", "_components.csv", "_summary.csv")  # summary last
CHUNK_ROWS = 200_000


def peak_memory_mb() -> float | None:
    """Peak memory of this process so far (peak working set on Windows, max RSS elsewhere)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                           [(f, ctypes.c_size_t) for f in ("PeakWorkingSetSize", "WorkingSetSize",
                                                           "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                                           "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                                           "PagefileUsage", "PeakPagefileUsage")]
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(max(counters.PeakWorkingSetSize, counters.PeakPagefileUsage) / 2**20, 1)
            return None
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


def instance_folder(slots_path: Path) -> str:
    """Output sub-folder of an instance, from its file name so that the slot CSVs can be moved freely."""
    match = NAME_PATTERN.search(slots_path.stem)
    if match is None:
        return slots_path.parent.name
    _, stations, _, seed = match.groups()
    return f"slots_g{stations}_strat_seed{seed}"


def output_paths(slots_path: Path, out_dir: Path) -> dict[str, Path]:
    folder = out_dir / instance_folder(slots_path)
    return {suffix: folder / f"{slots_path.stem}{suffix}" for suffix in SUFFIXES}


def conflict_pairs(component: CSP) -> list[tuple[str, str]]:
    """Conflicting slot pairs between different satellites of the component, as sorted slot_ids."""
    pairs = set()
    for v in component.vars:
        for t in v.domain:
            for c in component.conflicting_values(v, t):
                if t.slot_id < c.slot_id:
                    pairs.add((t.slot_id, c.slot_id))
    return sorted(pairs)


def component_record(rank: int, component: CSP, pairs: list[tuple[str, str]]) -> dict:
    owner = {t.slot_id: v.name for v in component.vars for t in v.domain}
    domains = [len(v.domain) for v in component.vars]
    return {
        "component": rank,
        "satellites": len(component.vars),
        "slots": sum(domains),
        "constraints": len({tuple(sorted((owner[a], owner[b]))) for a, b in pairs}),
        "conflict_pairs": len(pairs),
        "avg_domain": sum(domains) / len(domains),
        "max_domain": max(domains),
    }


def surviving_rows(slots_path: Path, component_of_slot: dict[str, int]) -> pd.DataFrame:
    """Rows of the surviving slots, every column read as text (written back unchanged)."""
    parts = []
    for chunk in pd.read_csv(slots_path, dtype=str, keep_default_na=False, chunksize=CHUNK_ROWS):
        chunk = chunk[chunk["slot_id"].isin(component_of_slot)]
        if not chunk.empty:
            parts.append(chunk)
    rows = pd.concat(parts, ignore_index=True) if parts else pd.read_csv(slots_path, dtype=str, nrows=0)
    rows["component"] = rows["slot_id"].map(component_of_slot).astype("int64")
    return rows.sort_values(["component", "satellite_name", "slot_id"], kind="stable", ignore_index=True)


def write_atomic(table: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    table.to_csv(tmp, index=False, compression="gzip" if path.name.endswith(".gz") else None)
    with open(tmp, "rb+") as f:  # on disk before the rename, so a power loss cannot leave a renamed empty file
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rebuild_components(prefix: Path) -> dict[int, tuple[CSP, dict[str, float]]]:
    """Rebuild every stored main component from the files of one instance (prefix = folder/stem):
    component -> (CSP, {slot_id: weight}), ready for csp_to_qubo."""
    slots = pd.read_csv(f"{prefix}_slots.csv.gz", usecols=COLUMNS + ["component"],
                        dtype={"slot_id": str, "satellite_name": str, "antenna_id": str})
    return {int(k): (build_csp(rows), dict(zip(rows["slot_id"], rows["weight"].astype(float))))
            for k, rows in slots.groupby("component", sort=True)}


def verify(prefix: Path, components: dict[int, CSP], pairs: dict[int, list[tuple[str, str]]],
           weight: dict[str, float]) -> None:
    """Rebuild the components from the files and compare them with the ones in memory."""
    from CSP_to_QUBO import csp_to_qubo
    rebuilt = rebuild_components(prefix)
    stored = pd.read_csv(f"{prefix}_conflicts.csv.gz", dtype={"slot_a": str, "slot_b": str})
    stored_pairs = {k: sorted(zip(g["slot_a"], g["slot_b"])) for k, g in stored.groupby("component")}
    assert sorted(rebuilt) == sorted(components), "different components"
    for k, original in components.items():
        csp, w = rebuilt[k]
        domains = lambda c: {v.name: sorted(t.slot_id for t in v.domain) for v in c.vars}
        assert domains(csp) == domains(original), f"component {k}: satellites or domains differ"
        assert conflict_pairs(csp) == pairs[k], f"component {k}: rebuilt conflict pairs differ"
        assert stored_pairs.get(k, []) == pairs[k], f"component {k}: stored conflict pairs differ"
        assert all(w[s] == weight[s] for s in w), f"component {k}: weights differ"
        q_rebuilt, map_rebuilt = csp_to_qubo(csp, w, encoding="domain_wall")
        q_original, map_original = csp_to_qubo(original, weight, encoding="domain_wall")
        assert q_rebuilt == q_original, f"component {k}: QUBO differs"
        assert map_rebuilt == map_original, f"component {k}: QUBO index map differs"
    print(f"  verify: {len(components)} components rebuilt from the files, satellites, domains, "
          f"conflict pairs and domain-wall QUBO identical")


def export(slots_path: Path, out_dir: Path, min_satellites: int, check: bool) -> dict:
    paths = output_paths(slots_path, out_dir)
    stem = slots_path.stem
    started = time.perf_counter()
    print(f"{stem}", flush=True)

    slots = pd.read_csv(slots_path, usecols=COLUMNS, dtype={"slot_id": str, "satellite_name": str,
                                                           "antenna_id": str})
    weight = dict(zip(slots["slot_id"], slots["weight"].astype(float)))
    csp = build_csp(slots)
    del slots
    slots_in = sum(len(v.domain) for v in csp.vars)
    constraints_before = csp.num_constraints()
    removed = dominance_reduction(csp, weight)
    components = split_connected_components(csp)
    reduced_seconds = time.perf_counter() - started

    main = {rank: c for rank, c in enumerate(components, start=1) if len(c.vars) >= min_satellites}
    pairs = {rank: conflict_pairs(c) for rank, c in main.items()}
    records = [component_record(rank, c, pairs[rank]) for rank, c in main.items()]
    component_of_slot = {t.slot_id: rank for rank, c in main.items() for v in c.vars for t in v.domain}
    trivial = [c for c in components if len(c.vars) < min_satellites]
    match = NAME_PATTERN.search(stem)
    n, g, d, seed = (int(x) for x in match.groups()) if match else (None,) * 4
    summary = {
        "instance": stem, "folder": instance_folder(slots_path), "seed": seed, "satellites": n, "stations": g,
        "elevation_deg": d, "cop_variables": len(csp.vars),
        "slots_in": slots_in, "slots_removed_dominance": removed, "slots_left": slots_in - removed,
        "constraints_before": constraints_before,
        "constraints_after": sum(r["constraints"] for r in records),
        "components": len(components), "singletons": sum(1 for c in components if len(c.vars) == 1),
        "trivial_components": len(trivial), "main_components": len(main),
        "largest_component_satellites": max((len(c.vars) for c in components), default=0),
        "main_satellites": sum(r["satellites"] for r in records),
        "main_slots": sum(r["slots"] for r in records),
        "main_conflict_pairs": sum(r["conflict_pairs"] for r in records),
        "max_main_domain": max((r["max_domain"] for r in records), default=0),
    }
    if not check:  # free the conflict index before reading the full rows
        del csp, components, main, trivial
        gc.collect()

    rows = surviving_rows(slots_path, component_of_slot)
    assert len(rows) == len(component_of_slot), "surviving slots missing from the slot CSV"
    conflicts = pd.DataFrame([(k, a, b) for k, ps in pairs.items() for a, b in ps],
                             columns=["component", "slot_a", "slot_b"])
    table = pd.DataFrame(records, columns=["component", "satellites", "slots", "constraints", "conflict_pairs",
                                           "avg_domain", "max_domain"])
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["peak_mb"] = peak_memory_mb()

    paths[SUFFIXES[0]].parent.mkdir(parents=True, exist_ok=True)
    write_atomic(rows, paths["_slots.csv.gz"])
    write_atomic(conflicts, paths["_conflicts.csv.gz"])
    write_atomic(table, paths["_components.csv"])
    write_atomic(pd.DataFrame([summary]), paths["_summary.csv"])
    size = sum(p.stat().st_size for p in paths.values())
    print(f"  {summary['cop_variables']} satellites, {slots_in} slots, {constraints_before} constraints; "
          f"dominance removed {removed} -> {summary['constraints_after']} constraints; "
          f"{summary['components']} components, {summary['main_components']} main "
          f"(largest {summary['largest_component_satellites']}), {summary['main_slots']} slots, "
          f"{summary['main_conflict_pairs']} conflict pairs kept; {size / 1e6:.2f} MB; "
          f"reduction {reduced_seconds:.1f} s, total {summary['seconds']:.1f} s, peak {summary['peak_mb']} MB",
          flush=True)
    if check:
        verify(paths["_summary.csv"].with_name(stem), main, pairs, weight)
    return summary


def collect(out_dir: Path) -> None:
    """Concatenate every instance's summary and components files of out_dir into
    out_dir/all_instances_summary.csv and out_dir/all_components.csv."""
    summaries = sorted(out_dir.glob("*/*_summary.csv"))
    if not summaries:
        print(f"no summaries in {out_dir}")
        return
    summary = pd.concat([pd.read_csv(p) for p in summaries], ignore_index=True)
    parts = []
    for p in summaries:
        table = pd.read_csv(p.with_name(p.name.replace("_summary.csv", "_components.csv")))
        table.insert(0, "instance", p.name[: -len("_summary.csv")])
        parts.append(table)
    components = pd.concat(parts, ignore_index=True)
    order = ["folder", "stations", "elevation_deg", "satellites", "seed"]
    summary = summary.sort_values(order, kind="stable", ignore_index=True)
    write_atomic(summary, out_dir / "all_instances_summary.csv")
    write_atomic(components, out_dir / "all_components.csv")
    print(f"{len(summary)} instances, {len(components)} main components -> "
          f"{out_dir / 'all_instances_summary.csv'}, {out_dir / 'all_components.csv'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slots", type=Path, nargs="*", help="path(s) of slot CSVs")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="root folder, one sub-folder per stations/seed (default: data/exp_datasets/components/)")
    parser.add_argument("--min-satellites", type=int, default=2,
                        help="smallest component stored (smaller ones are only counted)")
    parser.add_argument("--overwrite", action="store_true", help="redo instances already exported")
    parser.add_argument("--verify", action="store_true",
                        help="rebuild the components from the written files and compare with memory")
    parser.add_argument("--collect", action="store_true",
                        help="after the exports, gather all the instances of --out-dir into "
                             "all_instances_summary.csv and all_components.csv")
    args = parser.parse_args(argv)
    if not args.slots and not args.collect:
        parser.error("give slot CSVs and/or --collect")

    failed = []
    for slots_path in args.slots:
        if not slots_path.is_file():
            print(f"FAILED {slots_path}: slot CSV not found", flush=True)
            failed.append(slots_path)
            continue
        if not args.overwrite and output_paths(slots_path, args.out_dir)["_summary.csv"].is_file():
            print(f"skip {slots_path.stem}: already exported", flush=True)
            continue
        try:
            export(slots_path, args.out_dir, args.min_satellites, args.verify)
        except Exception:
            traceback.print_exc()
            print(f"FAILED {slots_path}", flush=True)
            failed.append(slots_path)
        gc.collect()
    if args.collect:
        collect(args.out_dir)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
