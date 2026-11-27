"""端到端冒烟：通过 HTTP API 演练 发布前暂停 -> 缺片回滚 -> 恢复 -> 完成 -> 对照参考。"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8123"


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def state():
    with urllib.request.urlopen(BASE + "/api/state") as r:
        return json.loads(r.read())


def wait_until(predicate, timeout=20, label=""):
    end = time.time() + timeout
    while time.time() < end:
        if predicate(state()):
            return state()
        time.sleep(0.1)
    raise AssertionError(f"等待超时: {label}")


# --- 场景 A：发布前暂停 -------------------------------------------------------
call("/api/arm", {"worker_id": 2, "when": "before"})
call("/api/start", {})

# 等到回滚发生（收集超时约 2.5s）
s = wait_until(lambda d: len(d["rollback_log"]) >= 1, timeout=12, label="首次回滚")
rb = s["rollback_log"][0]
print("回滚事件:", rb)
assert rb["missing_workers"] == [2]
assert rb["restored_version"] == 0
assert s["latest_version"] == 0
assert all(w["cursor"] == 0 for w in s["workers"]), "回滚后数据位置必须还原"
print("✔ 缺片即整步回滚到 v0，权重与数据位置全部还原")

# 恢复 worker 2，训练继续直到完成
call("/api/resume", {"worker_id": 2})
s = wait_until(lambda d: d["phase"] == "done", timeout=30, label="训练完成")
print("完成时检查点:", [c["version"] for c in s["checkpoints"]])
assert [c["version"] for c in s["checkpoints"]] == [0, 1, 2, 3, 4]
assert all(len(cp["shard_ranges"]) == 4 for cp in s["checkpoints"][1:]), "公布的版本必须 4 片齐全"
assert s["matches_reference"] is True
for w in s["workers"]:
    assert w["cursor"] == s["reference"]["cursors"][str(w["worker_id"])]
    assert w["weights"] == s["reference"]["weights"]
print("✔ 重试收敛：最终权重与数据位置与无故障参考训练完全一致")

# --- 场景 B：发布后暂停 -------------------------------------------------------
call("/api/reset", {})
call("/api/arm", {"worker_id": 1, "when": "after"})
call("/api/start", {})
s = wait_until(
    lambda d: 1 in d["paused_workers"] and d["latest_version"] >= 1, timeout=10, label="发布后暂停"
)
w1 = next(w for w in s["workers"] if w["worker_id"] == 1)
print(f"发布后暂停: 版本 v{s['latest_version']}, worker1 cursor={w1['cursor']}")
assert s["rollback_log"] == []
assert w1["cursor"] == 2  # 检查点已记录其推进位置
call("/api/resume", {"worker_id": 1})
s = wait_until(lambda d: d["phase"] == "done", timeout=30, label="场景B完成")
assert s["matches_reference"] is True
assert s["rollback_log"] == []
print("✔ 发布后暂停不破坏检查点，恢复后从下一数据位置继续，结果仍与参考一致")

# --- 手动中止（不等超时）-----------------------------------------------------
call("/api/reset", {})
call("/api/start", {})
wait_until(lambda d: d["phase"] == "collecting", timeout=10, label="进入收集")
time.sleep(0.15)  # 让部分分片先提交
r = call("/api/abort", {})
assert r["rollback_log"], "手动中止应产生回滚"
print("✔ 手动中止当前步也按缺片回滚:", r["rollback_log"][-1])
call("/api/reset", {})
print("\n全部端到端检查通过")
