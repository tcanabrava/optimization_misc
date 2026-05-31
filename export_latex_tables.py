import re
import sys
import numpy as np
from collections import defaultdict
from pathlib import Path


def parse_log(path: str) -> dict:
    data = {}

    current_run = None
    current_round = None
    current_metric = None   # 'PD', 'JSD', 'CKA'
    current_section = None  # 'pairwise', 'vs_global', 'vs_nonfed', 'geo'
    geo_parsed_this_round = False

    # Temporary buffers
    geo_mse = []
    geo_cosine = []

    def record():
        return data.setdefault((current_run, current_round), {
            'PD':  {},
            'JSD': {},
            'CKA': {},
            'geo': {'mse': [], 'cosine': []},
        })

    with open(path) as f:
        for raw in f:
            line = raw.strip()

            # ── Run / Round headers ────────────────────────────────────────
            m = re.match(r'Run (\d+)/\d+\s+Round (\d+)/\d+', line)
            if m:
                current_run   = int(m.group(1))
                current_round = int(m.group(2))
                current_metric = None
                current_section = None
                geo_parsed_this_round = False
                geo_mse = []
                geo_cosine = []
                continue

            if current_run is None:
                continue

            # ── Metric block headers ───────────────────────────────────────
            if line == 'PredictionDisagreement':
                current_metric = 'PD'
                current_section = None
                continue
            if line == 'JensenShannonDivergence':
                current_metric = 'JSD'
                current_section = None
                continue
            if line == 'CKA':
                current_metric = 'CKA'
                current_section = None
                continue

            # ── Section headers ────────────────────────────────────────────
            if re.search(r'Client Pairwise', line):
                current_section = 'pairwise'
                continue
            if re.search(r'Clients vs federated global', line):
                current_section = 'vs_global'
                continue
            if re.search(r'Clients vs non-federated\]', line):
                current_section = 'vs_nonfed'
                continue
            if line == '[Geometric similarity — Clients vs non-federated model]':
                current_section = 'geo'
                continue

            # ── Data lines ─────────────────────────────────────────────────
            if current_metric and current_section == 'pairwise':
                m = re.search(r'Mean pairwise \w+:\s*([\d.]+)\s*\|\s*(?:Max|Min):\s*([\d.]+)', line)
                if m:
                    rec = record()[current_metric]
                    rec['pairwise_mean']     = float(m.group(1))
                    rec['pairwise_extremum'] = float(m.group(2))

            elif current_metric and current_section == 'vs_global':
                m = re.search(r'Average \w+ vs federated global:\s*([\d.]+)', line)
                if m:
                    record()[current_metric]['vs_global_avg'] = float(m.group(1))

            elif current_metric and current_section == 'vs_nonfed':
                # Only the first client line appears (Client 0)
                m = re.search(r'Client\s+0\s+(?:disagreement|JSD|CKA):\s*([\d.]+)', line)
                if m:
                    record()[current_metric]['vs_nonfed_c0'] = float(m.group(1))

            elif current_section == 'geo' and not geo_parsed_this_round:
                m = re.search(r'Representation MSE:\s*([\d.]+)', line)
                if m:
                    geo_mse.append(float(m.group(1)))
                m = re.search(r'Avg cosine similarity:\s*([\d.]+)', line)
                if m:
                    geo_cosine.append(float(m.group(1)))
                # Once we have all 5 clients, save and mark done
                if len(geo_mse) == 5 and len(geo_cosine) == 5:
                    rec = record()
                    rec['geo']['mse']    = geo_mse[:]
                    rec['geo']['cosine'] = geo_cosine[:]
                    geo_parsed_this_round = True

    return data



def collect_by_round(data: dict, num_runs: int, num_rounds: int, extractor):
    by_round = defaultdict(list)
    for (run, rnd), rec in data.items():
        try:
            by_round[rnd].append(extractor(rec))
        except (KeyError, TypeError, IndexError):
            pass
    means = []
    stds  = []
    for rnd in range(1, num_rounds + 1):
        vals = by_round[rnd]
        means.append(np.mean(vals) if vals else float('nan'))
        stds.append(np.std(vals)  if vals else float('nan'))
    return means, stds


def fmt(mean, std, decimals=4):
    f = f".{decimals}f"
    return f"${mean:{f}} \\pm {std:{f}}$"


def table(caption: str, label: str, header: list[str], rows: list[list[str]]) -> str:
    ncols = len(header)
    col_spec = "c" * ncols
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)

def main():
    log_path = "experiment_6.log"
    out_path = Path("tables.tex")

    print(f"Parsing {log_path} ...")
    data = parse_log(log_path)

    num_rounds = 10
    num_runs   = 10

    blocks = []

    blocks.append(
        "% Generated by export_latex_tables.py\n"
        "% Requires: \\usepackage{booktabs}\n"
    )

    pd_mean,  pd_std  = collect_by_round(data, num_runs, num_rounds, lambda r: r['PD']['pairwise_mean'])
    jsd_mean, jsd_std = collect_by_round(data, num_runs, num_rounds, lambda r: r['JSD']['pairwise_mean'])
    cka_mean, cka_std = collect_by_round(data, num_runs, num_rounds, lambda r: r['CKA']['pairwise_mean'])

    rows1 = []
    for i in range(num_rounds):
        rows1.append([
            str(i + 1),
            fmt(pd_mean[i],  pd_std[i]),
            fmt(jsd_mean[i], jsd_std[i], decimals=6),
            fmt(cka_mean[i], cka_std[i]),
        ])

    blocks.append(table(
        caption="Mean pairwise client divergence/similarity per communication round (mean $\\pm$ std over 10 runs).",
        label="tab:pairwise",
        header=["Round", "PD (mean)", "JSD (mean)", "CKA (mean)"],
        rows=rows1,
    ))

    pd_g_mean,  pd_g_std  = collect_by_round(data, num_runs, num_rounds, lambda r: r['PD']['vs_global_avg'])
    jsd_g_mean, jsd_g_std = collect_by_round(data, num_runs, num_rounds, lambda r: r['JSD']['vs_global_avg'])
    cka_g_mean, cka_g_std = collect_by_round(data, num_runs, num_rounds, lambda r: r['CKA']['vs_global_avg'])

    rows2 = []
    for i in range(num_rounds):
        rows2.append([
            str(i + 1),
            fmt(pd_g_mean[i],  pd_g_std[i]),
            fmt(jsd_g_mean[i], jsd_g_std[i], decimals=6),
            fmt(cka_g_mean[i], cka_g_std[i]),
        ])

    blocks.append(table(
        caption="Average client drift from the aggregated global model per round (mean $\\pm$ std over 10 runs).",
        label="tab:vs_global",
        header=["Round", "PD vs Global", "JSD vs Global", "CKA vs Global"],
        rows=rows2,
    ))

    # ── Table 3: Client 0 vs non-federated baseline ─────────────────────────
    pd_nf_mean,  pd_nf_std  = collect_by_round(data, num_runs, num_rounds, lambda r: r['PD']['vs_nonfed_c0'])
    jsd_nf_mean, jsd_nf_std = collect_by_round(data, num_runs, num_rounds, lambda r: r['JSD']['vs_nonfed_c0'])
    cka_nf_mean, cka_nf_std = collect_by_round(data, num_runs, num_rounds, lambda r: r['CKA']['vs_nonfed_c0'])

    rows3 = []
    for i in range(num_rounds):
        rows3.append([
            str(i + 1),
            fmt(pd_nf_mean[i],  pd_nf_std[i]),
            fmt(jsd_nf_mean[i], jsd_nf_std[i], decimals=6),
            fmt(cka_nf_mean[i], cka_nf_std[i]),
        ])

    blocks.append(table(
        caption="Global federated model divergence from non-federated baseline per round (mean $\\pm$ std over 10 runs). PD and JSD measure divergence (lower is better); CKA measures similarity (higher is better).",
        label="tab:vs_nonfed",
        header=["Round", "PD vs Non-Fed", "JSD vs Non-Fed", "CKA vs Non-Fed"],
        rows=rows3,
    ))

    # ── Table 4: Geometric similarity (MSE / cosine) ────────────────────────
    mse_mean, mse_std = collect_by_round(
        data, num_runs, num_rounds,
        lambda r: np.mean(r['geo']['mse']) if r['geo']['mse'] else float('nan')
    )
    cos_mean, cos_std = collect_by_round(
        data, num_runs, num_rounds,
        lambda r: np.mean(r['geo']['cosine']) if r['geo']['cosine'] else float('nan')
    )

    rows4 = []
    for i in range(num_rounds):
        rows4.append([
            str(i + 1),
            fmt(mse_mean[i], mse_std[i]),
            fmt(cos_mean[i], cos_std[i]),
        ])

    blocks.append(table(
        caption="Geometric similarity between client FC1 representations and the non-federated baseline per round (mean $\\pm$ std over 10 runs).",
        label="tab:geometric",
        header=["Round", "MSE (avg clients)", "Cosine Similarity (avg clients)"],
        rows=rows4,
    ))

    output = "\n\n".join(blocks) + "\n"
    out_path.write_text(output)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
