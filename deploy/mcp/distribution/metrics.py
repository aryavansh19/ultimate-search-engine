"""Summarize a window of server logs locally. Never echo raw log lines."""
import math
import re
import sys
from collections import Counter, defaultdict

event = re.compile(
    r"\bMCP tool=(search_bookmarks|get_bookmark|list_bookmarks|list_collections|get_collection) "
    r"status=(ok|access_denied|premium_required|not_found|invalid_cursor|unavailable) duration_ms=([0-9]{1,8})\s*$"
)
latency = defaultdict(list)
statuses = Counter()
limited = 0
for line in sys.stdin:
    if line.rstrip().endswith("MCP rate_limited"):
        limited += 1
    match = event.search(line)
    if match:
        tool, status, ms = match.groups()
        latency[tool].append(int(ms))
        statuses[tool, status] += 1

print("| Tool | Calls | OK | Unavailable | Other | p50 ms | p95 ms |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name, samples in sorted(latency.items()):
    samples.sort()
    count = len(samples)
    ok = statuses[name, "ok"]
    failed = statuses[name, "unavailable"]
    median = samples[(count - 1) // 2]
    p95 = samples[math.ceil(count * .95) - 1]
    print(f"| {name} | {count} | {ok} | {failed} | {count-ok-failed} | {median} | {p95} |")
print(f"\nRate-limited MCP requests in this window — {limited}")
if not latency:
    sys.exit("No tool timing events found. Check log level and time window.")
