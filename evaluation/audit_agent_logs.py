"""Аудит изоляции агентов разметки C (Claude Code, 2026-12-09): какие файлы открывали подагенты.

Читает журналы подагентов Claude Code (jsonl) и считает вызовы инструментов, пути вне рабочей папки
разметки и обращения к файлам эталона/результатов/меток. Выводит только агрегаты (без текстов отчётов).

    python -I -X utf8 evaluation/audit_agent_logs.py <папка_журналов_проекта> <рабочая_папка_разметки> <id ...>
Выход: results/h75/agent_isolation_audit.csv
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SENSITIVE = re.compile(r"stageA|human|part\d|_another|results|css|protocol|linkage|_center_only|claude_labels|rules_labels", re.I)
RUNS = {"relabel/": "v3.3 run 1", "relabel2/": "v3.3 run 2", "relabel34/": "v3.4 post hoc"}


def audit(log_dir, work_dir, ids):
    work = work_dir.replace("\\", "/").lower().rstrip("/")
    rows = []
    for i in ids:
        f = glob.glob(str(Path(log_dir) / "*" / "subagents" / f"agent-{i}.jsonl"))[0]
        tools, outside, sens, models, ts, run = collections.Counter(), set(), 0, collections.Counter(), [], "?"
        thinking = 0
        for line in open(f, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("timestamp"):
                ts.append(d["timestamp"])
            if d.get("type") != "assistant":
                continue
            models[d["message"].get("model")] += 1
            for c in d["message"].get("content", []):
                if not isinstance(c, dict):
                    continue
                thinking += c.get("type") == "thinking"
                if c.get("type") != "tool_use":
                    continue
                tools[c["name"]] += 1
                s = json.dumps(c.get("input", {}), ensure_ascii=False).replace("\\\\", "/").replace("\\", "/")
                for p in re.findall(r"[A-Za-z]:/[^\"'\s|;&>]+|/c/[^\"'\s|;&>]+", s):
                    if not p.lower().startswith(work) and work.split(":/", 1)[-1] not in p.lower():
                        outside.add(p)
                    for k, v in RUNS.items():
                        if "/" + k in p.lower():
                            run = v
                sens += bool(SENSITIVE.search(s.lower().replace(work, "")))
        rows.append({"run": run, "agent_start_utc": ts[0][:16], "tool_calls": sum(tools.values()),
                     "reads": tools["Read"], "writes": tools["Write"] + tools["Edit"], "bash": tools["Bash"],
                     "grep_glob": tools["Grep"] + tools["Glob"], "paths_outside_workdir": len(outside),
                     "reference_or_result_file_access": sens, "model": ";".join(m for m in models if m),
                     "extended_thinking_blocks": thinking})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    T = audit(sys.argv[1], sys.argv[2], sys.argv[3:])
    out = ROOT / "results" / "h75" / "agent_isolation_audit.csv"
    T.to_csv(out, index=False, encoding="utf-8-sig")
    print(T.to_string(index=False))
