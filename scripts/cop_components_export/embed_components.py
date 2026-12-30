"""Minor embedding of the QUBO of every stored sub-problem, on an ideal D-Wave hardware graph (no QPU).

Reads the main components written by export_components.py (<stem>_slots.csv.gz in
data/exp_datasets/components/<slot folder>/), rebuilds each one as a CSP (build_csp), translates it to
a QUBO with csp_to_qubo (src/CSP_to_QUBO.py, default penalties, --encoding) and embeds the QUBO graph
(one node per binary variable, one edge per non-zero off-diagonal coefficient) with minorminer into
the ideal hardware graph of --topology, as scripts/visualization/qubo_embedding.py (branch qpu-exp)
does for single components. No D-Wave token or QPU access is used: the hardware graph is the full
chip from dwave_networkx, without the faulty qubits of a real machine, so an embedding found here may
still need small changes on the actual QPU.

Topologies: zephyr = Advantage2 (Z12 t4, 4800 qubits, the solver of the November QPU runs),
pegasus = Advantage (P16, 5640 qubits).

Components with more QUBO variables than the chip has qubits cannot be embedded: they are recorded as
too_large without calling minorminer. minorminer is heuristic and random: --seed fixes it, --tries
restarts it and --timeout bounds the whole search for one component; a component without an
embedding within the timeout is recorded as not_found (that does not prove none exists).

Output, in <out-dir>/<slot folder>/, for each instance:
    <stem>_embedding_<topology>_<encoding>.json.gz  per component: {bit: [qubits]} chains and the
                                                    QUBO index map {slot_id: [bit, next_bit]}, so the
                                                    chains can be tied back to slots
    <stem>_embedding_<topology>_<encoding>.csv      one row per main component (written last, marks
                                                    the instance as done; --overwrite redoes it):
        component, satellites, slots, qubo_variables, qubo_couplers, status (embedded / not_found /
        too_large / error), physical_qubits, chain_length_max, chain_length_mean, chain_couplers,
        seconds
--collect gathers every instance of --out-dir into all_embeddings_<topology>_<encoding>.csv.

Example:
    .venv/Scripts/python.exe scripts/cop_components_export/embed_components.py \
        data/exp_datasets/components/slots_g50_strat_seed56229281/*_slots.csv.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import networkx as nx
import pandas as pd

warnings.filterwarnings("ignore", message="dwave-networkx is deprecated", category=DeprecationWarning)
import dwave_networkx as dnx  # noqa: E402
import minorminer  # noqa: E402
from dwave.embedding import is_valid_embedding  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "visualization"))
from CSP_to_QUBO import csp_to_qubo  # noqa: E402
from cop_conflict_graph import COLUMNS, build_csp  # noqa: E402

DEFAULT_IN_DIR = PROJECT_ROOT / "data" / "exp_datasets" / "components"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "exp_datasets" / "embeddings"
TOPOLOGIES = {"zephyr": lambda: dnx.zephyr_graph(12, 4), "pegasus": lambda: dnx.pegasus_graph(16)}
ENCODINGS = ("domain_wall", "one_hot")


def qubo_graph(Q: dict[tuple[int, int], float]) -> nx.Graph:
    """One node per binary variable, one edge per non-zero off-diagonal coefficient."""
    S = nx.Graph()
    for (i, j), coeff in Q.items():
        S.add_node(i)
        S.add_node(j)
        if i != j and coeff != 0:
            S.add_edge(i, j)
    return S


def embed(S: nx.Graph, T: nx.Graph, seed: int, tries: int, timeout: float) -> dict[int, list[int]] | None:
    """minorminer embedding of S into T, None if none is found; isolated variables (no coupler) get a
    free qubit each."""
    chains = minorminer.find_embedding(list(S.edges), T, random_seed=seed, tries=tries, timeout=timeout) \
        if S.number_of_edges() else {}
    if S.number_of_edges() and not chains:
        return None
    chains = {int(b): [int(q) for q in qs] for b, qs in chains.items()}
    used = {q for qs in chains.values() for q in qs}
    free = (q for q in sorted(T) if q not in used)
    for b in S:
        if b not in chains:
            chains[int(b)] = [next(free)]
    if not is_valid_embedding(chains, S, T):
        raise RuntimeError("minorminer returned an invalid embedding")
    return chains


def chain_couplers(chains: dict[int, list[int]], T: nx.Graph) -> int:
    """Hardware couplers inside chains (they carry the chain strength, not the problem)."""
    owner = {q: b for b, qs in chains.items() for q in qs}
    return sum(1 for p, q in T.subgraph(owner).edges if owner[p] == owner[q])


def write_atomic(path: Path, write) -> None:
    """Write through write(tmp_path), flush to disk, then rename: a crash never leaves a half file."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def embed_instance(slots_gz: Path, out_dir: Path, T: nx.Graph, topology: str, encoding: str, seed: int,
                   tries: int, timeout: float, overwrite: bool) -> str:
    stem = slots_gz.name.removesuffix("_slots.csv.gz")
    folder = out_dir / slots_gz.parent.name
    table_path = folder / f"{stem}_embedding_{topology}_{encoding}.csv"
    chains_path = folder / f"{stem}_embedding_{topology}_{encoding}.json.gz"
    if table_path.exists() and not overwrite:
        return "skipped (done)"
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    slots = pd.read_csv(slots_gz, usecols=COLUMNS + ["component"],
                        dtype={"slot_id": str, "satellite_name": str, "antenna_id": str})
    rows, stored = [], {}
    for component, group in slots.groupby("component", sort=True):
        t0 = time.perf_counter()
        row = {"component": int(component), "satellites": group["satellite_name"].nunique(), "slots": len(group)}
        try:
            if len(group) > T.number_of_nodes():   # at least one QUBO variable per slot: cannot fit
                row.update(status="too_large")
            else:
                csp = build_csp(group)
                Q, index_map = csp_to_qubo(csp, dict(zip(group["slot_id"], group["weight"].astype(float))),
                                           encoding=encoding)
                S = qubo_graph(Q)
                row.update(qubo_variables=S.number_of_nodes(), qubo_couplers=S.number_of_edges())
                chains = None if S.number_of_nodes() > T.number_of_nodes() else embed(S, T, seed, tries, timeout)
                if chains is None:
                    row.update(status="too_large" if S.number_of_nodes() > T.number_of_nodes() else "not_found")
                else:
                    lengths = [len(qs) for qs in chains.values()]
                    row.update(status="embedded", physical_qubits=sum(lengths), chain_length_max=max(lengths),
                               chain_length_mean=round(sum(lengths) / len(lengths), 4),
                               chain_couplers=chain_couplers(chains, T))
                    stored[str(int(component))] = {"chains": {str(b): qs for b, qs in chains.items()},
                                                   "index_map": {s: list(v) for s, v in index_map.items()}}
        except Exception as exc:  # noqa: BLE001  one bad component must not stop the batch
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
        row["seconds"] = round(time.perf_counter() - t0, 3)
        rows.append(row)
    columns = ["component", "satellites", "slots", "qubo_variables", "qubo_couplers", "status", "physical_qubits",
               "chain_length_max", "chain_length_mean", "chain_couplers", "seconds", "error"]
    table = pd.DataFrame(rows).reindex(columns=columns)

    def write_chains(tmp):
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"topology": topology, "encoding": encoding, "seed": seed, "tries": tries,
                       "timeout": timeout, "components": stored}, f, separators=(",", ":"))
    write_atomic(chains_path, write_chains)
    write_atomic(table_path, lambda tmp: table.to_csv(tmp, index=False))   # last: marks the instance done
    counts = table["status"].value_counts().to_dict()
    return f"{len(table)} components {counts} ({time.perf_counter() - started:.1f} s)"


def collect(out_dir: Path, topology: str, encoding: str) -> None:
    parts = []
    for path in sorted(out_dir.glob(f"*/*_embedding_{topology}_{encoding}.csv")):
        table = pd.read_csv(path)
        table.insert(0, "instance", path.name.removesuffix(f"_embedding_{topology}_{encoding}.csv"))
        parts.append(table)
    if not parts:
        print(f"no embeddings in {out_dir}")
        return
    everything = pd.concat(parts, ignore_index=True)
    target = out_dir / f"all_embeddings_{topology}_{encoding}.csv"
    write_atomic(target, lambda tmp: everything.to_csv(tmp, index=False))
    print(f"{len(parts)} instances, {len(everything)} components -> {target}")
    print(everything["status"].value_counts().to_string())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slots", type=Path, nargs="*", help="<stem>_slots.csv.gz files from export_components.py")
    parser.add_argument("--topology", choices=list(TOPOLOGIES), default="zephyr")
    parser.add_argument("--encoding", choices=ENCODINGS, default="domain_wall")
    parser.add_argument("--seed", type=int, default=0, help="minorminer random seed")
    parser.add_argument("--tries", type=int, default=10, help="minorminer restarts")
    parser.add_argument("--timeout", type=float, default=60.0, help="minorminer time limit per component (s)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true", help="redo instances already embedded")
    parser.add_argument("--collect", action="store_true", help="gather all instances into one CSV")
    args = parser.parse_args(argv)
    if args.collect:
        collect(args.out_dir, args.topology, args.encoding)
        return
    if not args.slots:
        parser.error("give <stem>_slots.csv.gz files, or --collect")
    T = TOPOLOGIES[args.topology]()
    failed = 0
    for path in args.slots:
        print(f"{path.name}: ", end="", flush=True)
        try:
            print(embed_instance(path, args.out_dir, T, args.topology, args.encoding, args.seed, args.tries,
                                 args.timeout, args.overwrite), flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print("FAILED", flush=True)
            traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
