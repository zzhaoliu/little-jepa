"""Refresh the line links in PUSH-T.md's index. Touches only the index rows."""
import pathlib
import re

path = pathlib.Path(__file__).with_name("PUSH-T.md")
lines = path.read_text().split("\n")

where, section = {}, None
for number, line in enumerate(lines, 1):
    if head := re.match(r"## (Build log|E\d+)", line):
        section = head[1]
        where[section] = number
    elif section == "E53" and (item := re.match(r"(\d+)\. ", line)):
        where.setdefault(f"E53.{item[1]}", number)

linked = set()
for i, line in enumerate(lines):
    if row := re.match(r"\| (Build log|E\d+(?:\.\d+)?) \|.*\| \[\d+\]\(#L\d+\) \|$", line):
        number = where[row[1]]  # KeyError: the index names an entry that does not exist
        lines[i] = re.sub(r"\[\d+\]\(#L\d+\) \|$", f"[{number}](#L{number}) |", line)
        linked.add(row[1])
path.write_text("\n".join(lines))
print(f"{len(linked)} links refreshed; entries missing from the index: {sorted(set(where) - linked) or 'none'}")
