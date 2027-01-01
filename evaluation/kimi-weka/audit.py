"""Pair the sealed CPU trajectory with a separately completed SGLang run."""

from itertools import combinations
from statistics import mean

from common import PANELS, load, read_panel, require, token_digest
from orders import ordering
from serve_check import CONFIG


def check_events(ts, counts, rows, measured):
    index = {r["key"]: r for r in rows}
    require(len(rows) == len(ts) and index.keys() == ts.keys(), "Missing or repeated turn")
    for k, t in ts.items():
        r = index[k]
        require(r["inp"] == t.size and r["digest"] == token_digest(t.tokens()), f"Prompt {k}")
        require(type(r["out"]) is int and r["out"] == counts[k], f"Output {k}")
        hit = r["cached"]
        require(type(hit) is int and 0 <= hit <= t.size and hit % 64 == 0, f"Hits {k}")
        require(r["end"] >= r["sent"] >= 0, f"Clock {k}")
        if measured:
            require(type(r["retractions"]) is int and r["retractions"] >= 0, f"Retries {k}")
        else:
            require(r["sent"] <= r["ready"] <= r["admit"] <= r["end"], f"Admission {k}")
        # Check release constraints against each path's own realized events.
        due = t.floor if k == t.root else index[t.root]["sent"] + t.floor - ts[t.root].floor
        same = join = None
        for parent, event, lag, kind in t.edges:
            release = index[parent][event] + lag
            due = max(due, release)
            if kind == "same":
                same = release
            if kind == "join":
                join = max(join or 0, release)
        if same is not None and join is not None and join > same:
            due = max(due, same + t.gap)
        require(r["sent"] >= due if measured else r["sent"] == due, f"Dependency {k}")
    return index


def rank(rows, key, field):
    return 1 + sum(r[field] < rows[key][field] for r in rows.values())


def reversals(pred, obs, field):
    return sum((pred[i][field] - pred[j][field]) * (obs[i][field] - obs[j][field]) < 0
               for i, j in combinations(pred, 2))


def pair(name, inputs, forecast, sha256, ref):
    require(ref["prediction"] == sha256 and ref["panel"] == name,
            "Reference is for a different forecast")
    require(ref["cold"] is True and ref["config"] == CONFIG, "Different server configuration")
    ts, counts = read_panel(inputs, name)
    pred = check_events(ts, counts, forecast, False)
    obs = check_events(ts, counts, ref["rows"], True)
    options, orders = ordering(ref["rows"], ref["prefill"], pred)
    # An independent, partial check of the order from phase durations. Avoid
    # ties and microsecond-scale noise in output timestamp conversion.
    forward = {k: r["phases_ns"]["first_forward"] for k, r in obs.items()
               if "first_forward" in r["phases_ns"]}
    comparable = [(i, j) for i, j in combinations(forward, 2) if abs(forward[i]-forward[j]) > 10000]
    forward_flips = sum((pred[i]["admit"] - pred[j]["admit"]) * (forward[i] - forward[j]) < 0
                        for i, j in comparable)
    records = []
    for k in sorted(obs, key=lambda key: (obs[key]["sent"], key)):
        p, r = pred[k], obs[k]
        snap = p["snapshot"]
        a = orders[k]
        records.append(dict(
            panel=name, key=k, input_tokens=r["inp"], weka_out=counts[k],
            generated=r["out"], cpu_hits=p["cached"], sglang_hits=r["cached"],
            delta_tokens=p["cached"] - r["cached"],
            cpu_sent_ns=p["sent"], http_sent_ns=r["sent"],
            server_received_ns=r["phases_ns"].get("received", ""),
            cpu_admit_ns=p["admit"], cpu_admit_rank=rank(pred, k, "admit"),
            **a,
            server_first_forward_est_ns=r["phases_ns"].get("first_forward", ""),
            cpu_end_ns=p["end"], http_end_ns=r["end"],
            cpu_end_rank=rank(pred, k, "end"), http_end_rank=rank(obs, k, "end"),
            sglang_retractions=r["retractions"], cpu_full_match=p["full"],
            cpu_peers=" ".join(str(i) for i in snap["peers"]),
            cpu_queue=snap["queue"], cpu_full_evictions=snap["full_evictions"],
            cpu_state_evictions=snap["state_evictions"], prompt_sha256=r["digest"],
        ))
    n = sum(r["input_tokens"] for r in records)
    hp = sum(r["cpu_hits"] for r in records)
    hm = sum(r["sglang_hits"] for r in records)
    discrepancy = sum(abs(r["delta_tokens"]) for r in records)
    row = dict(
        panel=name, timing="source" if name in PANELS[:3] else "controlled",
        requests=len(records), input_tokens=n, generated=sum(counts.values()),
        cpu_hits=hp, sglang_hits=hm, cpu_pct=100*hp/n, sglang_pct=100*hm/n,
        signed_pp=100*(hp-hm)/n, abs_pp=100*abs(hp-hm)/n,
        exact_turns=sum(r["delta_tokens"] == 0 for r in records),
        abs_token_delta=discrepancy, uncancelled_pp=100*discrepancy/n,
        send_reversals=reversals(pred, obs, "sent"), end_reversals=reversals(pred, obs, "end"),
        prefill_batches=len(ref["prefill"]), feasible_assignments=options,
        strict_prefill_pairs=sum(r["strict_predecessors"] for r in records) if options else "",
        cpu_ties=sum(r["tied_cpu_predecessors"] for r in records) if options else "",
        prefill_reversals=sum(len(r["reversed_predecessors"].split())
                              for r in records) if options else "",
        forward_estimates=len(forward), forward_pairs=len(comparable), forward_reversals=forward_flips,
        sglang_retractions=sum(r["sglang_retractions"] for r in records),
        cpu_seconds=max(r["end"] for r in forecast)/1e9,
        http_seconds=max(r["end"] for r in ref["rows"])/1e9,
    )
    return row, records


def group(label, panels):
    def total(field):
        return sum(r[field] for r in panels)
    n, hp, hm = total("input_tokens"), total("cpu_hits"), total("sglang_hits")
    return dict(
        group=label, panels=len(panels), requests=total("requests"),
        input_tokens=n, generated=total("generated"),
        cpu_hits=hp, sglang_hits=hm, cpu_pct=100*hp/n, sglang_pct=100*hm/n,
        signed_pp=100*(hp-hm)/n, pooled_abs_pp=100*abs(hp-hm)/n,
        panel_mae_pp=mean(r["abs_pp"] for r in panels),
        worst_panel_pp=max(r["abs_pp"] for r in panels),
        exact_turns=total("exact_turns"), uncancelled_pp=100*total("abs_token_delta")/n,
    )


def score(inputs, forecast, sha256, references, names=PANELS):
    panels, turns = [], []
    for name in names:
        measured = load(references / (name + ".json"))
        row, records = pair(name, inputs, forecast[name], sha256, measured)
        panels.append(row)
        turns.extend(records)
        print(f"{name:9} CPU {row['cpu_pct']:9.5f}%  SGLang {row['sglang_pct']:9.5f}%  "
              f"delta {row['signed_pp']:+9.5f} pp  exact {row['exact_turns']}/{row['requests']}")
    if "serial" in names and "near" in names:
        def workload(panel):
            return {r["key"]: (r["prompt_sha256"], r["input_tokens"], r["weka_out"])
                    for r in turns if r["panel"] == panel}
        require(workload("serial") == workload("near"), "Mismatched serial and near workloads")
    groups = []
    for label in ("source", "controlled", "all"):
        selected = [r for r in panels if label in (r["timing"], "all")]
        if not selected:
            continue
        row = group(label, selected)
        groups.append(row)
        print(f"{label:10} pooled {row['signed_pp']:+.6f} pp  "
              f"panel MAE {row['panel_mae_pp']:.6f} pp  worst {row['worst_panel_pp']:.6f} pp")
    return {"summary": panels, "turns": turns, "groups": groups}
