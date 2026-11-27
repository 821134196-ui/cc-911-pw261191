"""引擎确定性测试：python -I -m unittest tests.test_engine -v"""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training_sim.engine import TrainingEngine  # noqa: E402


def make_engine(**overrides) -> TrainingEngine:
    defaults = dict(
        num_workers=4,
        rows_per_worker=8,
        batch_size=2,
        total_steps=4,
        compute_delay=0.0,
        collect_timeout=1.0,
    )
    defaults.update(overrides)
    return TrainingEngine(**defaults)


class ReferenceAndHappyPathTests(unittest.TestCase):
    def test_reference_deterministic(self):
        e1, e2 = make_engine(), make_engine()
        self.assertEqual(e1.ref_weights, e2.ref_weights)
        self.assertEqual(e1.ref_cursors, e2.ref_cursors)
        # 参考训练每 worker 恰好消费 total_steps * batch_size 行
        for wid in e1.worker_ids:
            self.assertEqual(e1.ref_cursors[wid], 8)  # 4 步 * 2 行，数据耗尽

    def test_full_run_without_faults_matches_reference(self):
        e = make_engine()
        e.start()
        e.wait_until_done(timeout=15)
        snap = e.snapshot()
        self.assertEqual(snap["phase"], "done")
        # 初始 v0 + 每步一个检查点
        self.assertEqual([cp["version"] for cp in snap["checkpoints"]], [0, 1, 2, 3, 4])
        # 每个公布的检查点都包含全部 worker 的分片（屏障原子性）
        for cp in snap["checkpoints"][1:]:
            self.assertEqual(len(cp["shard_ranges"]), e.num_workers)
        self.assertTrue(snap["matches_reference"])
        self.assertEqual(snap["rollback_log"], [])
        for w in snap["workers"]:
            self.assertEqual(w["cursor"], e.ref_cursors[w["worker_id"]])

    def test_worker_replicas_always_identical(self):
        e = make_engine()
        e.start()
        e.wait_until_done(timeout=15)
        snap = e.snapshot()
        ws = [tuple(w["weights"]) for w in snap["workers"]]
        self.assertEqual(len(set(ws)), 1)


class RollbackTests(unittest.TestCase):
    def test_missing_shard_rolls_back_to_last_complete_version(self):
        e = make_engine()
        # 第 1 步：worker 3 在提交前暂停
        e.arm_pause_before_next(3)
        e.drive_begin_collect()
        self.assertEqual(e.phase, "collecting")
        self.assertEqual(sorted(e.pending_shards.keys()), [0, 1, 2])

        # 手动中止（等价于等超时）触发回滚
        e.drive_rollback("manual_abort")
        self.assertEqual(e.phase, "idle")
        self.assertEqual(len(e.rollback_log), 1)
        rb = e.rollback_log[0]
        self.assertEqual(rb["missing_workers"], [3])
        self.assertEqual(rb["restored_version"], 0)

        snap = e.snapshot()
        # 权重与数据位置全部还原到 v0
        for w in snap["workers"]:
            self.assertEqual(w["cursor"], 0)
            self.assertEqual(w["weights"], [0.0, 0.0, 0.0])
        self.assertEqual(snap["latest_version"], 0)
        # 没有产生任何新检查点
        self.assertEqual(len(snap["checkpoints"]), 1)

    def test_timeout_triggers_rollback_automatically(self):
        e = make_engine(collect_timeout=0.15)
        e.arm_pause_before_next(0)
        e.start()
        deadline = time.time() + 5
        while time.time() < deadline and not e.rollback_log:
            time.sleep(0.02)
        self.assertTrue(e.rollback_log)
        self.assertIn(0, e.rollback_log[0]["missing_workers"])
        e.stop()

    def test_retry_after_rollback_converges_to_reference(self):
        e = make_engine()
        # 第 2 步制造一次回滚
        e.drive_begin_collect()
        e.drive_publish()
        cp1 = e.checkpoints[-1]
        self.assertEqual(cp1.version, 1)

        e.pause_worker(1)  # 收集开始前已暂停 → 第 2 步缺片
        e.drive_begin_collect()
        self.assertNotIn(1, e.pending_shards)
        e.drive_rollback("manual_abort")
        # 回滚后：分片推进被撤销，位置回到 v1
        self.assertEqual(e.cursors[1], cp1.cursors[1])
        self.assertEqual(e.worker_weights[1], cp1.weights)

        # 恢复 worker 1，重新跑完剩余步
        e.resume_worker(1)
        while e.phase != "done":
            e.drive_begin_collect()
            e.drive_publish()
        snap = e.snapshot()
        self.assertEqual(snap["phase"], "done")
        self.assertTrue(snap["matches_reference"])
        self.assertEqual(len(e.rollback_log), 1)
        for w in snap["workers"]:
            self.assertEqual(w["cursor"], e.ref_cursors[w["worker_id"]])
            self.assertEqual(w["weights"], snap["reference"]["weights"])

    def test_rollback_then_another_failure_then_success(self):
        e = make_engine()
        # 连续两次在不同 worker 上失败，最终仍应收敛
        e.arm_pause_before_next(2)
        e.drive_begin_collect()
        e.drive_rollback("manual_abort")
        e.resume_worker(2)

        e.arm_pause_before_next(0)
        e.drive_begin_collect()
        e.drive_rollback("manual_abort")
        e.resume_worker(0)

        while e.phase != "done":
            e.drive_begin_collect()
            e.drive_publish()
        self.assertTrue(e.snapshot()["matches_reference"])
        self.assertEqual(len(e.rollback_log), 2)


class PauseResumeTests(unittest.TestCase):
    def test_pause_after_publish_keeps_checkpoint(self):
        e = make_engine()
        e.arm_pause_after_next(1)
        e.drive_begin_collect()
        e.drive_publish()
        # 检查点 v1 已公布，worker 1 带着新检查点暂停
        self.assertIn(1, e.paused)
        self.assertEqual(e.checkpoints[-1].version, 1)
        # 暂停发生在公布之后，不影响已公布版本的数据位置
        self.assertEqual(e.cursors[1], 2)
        self.assertEqual(len(e.rollback_log), 0)

        # 恢复后从下一数据位置继续，跑完剩余步
        e.resume_worker(1)
        while e.phase != "done":
            e.drive_begin_collect()
            e.drive_publish()
        snap = e.snapshot()
        self.assertTrue(snap["matches_reference"])
        self.assertEqual(snap["rollback_log"], [])

    def test_resume_during_collect_still_publishes_same_step(self):
        e = make_engine()
        # 第 1 步收集中暂停 worker 2，在超时前恢复 → 本步仍可正常公布
        e.drive_begin_collect()
        e.pause_worker(2)  # worker 2 此时已提交（无延迟），暂停只影响后续
        self.assertIn(2, e.pending_shards)
        e.drive_publish()
        self.assertEqual(e.checkpoints[-1].version, 1)

        # 下一步开始前保持暂停 → 缺片
        e.drive_begin_collect()
        self.assertNotIn(2, e.pending_shards)
        e.resume_worker(2)  # 收集中恢复，补交分片
        # 等待补交线程完成
        deadline = time.time() + 2
        while time.time() < deadline and 2 not in e.pending_shards:
            time.sleep(0.01)
        self.assertIn(2, e.pending_shards)
        e.drive_publish()
        self.assertEqual(e.checkpoints[-1].version, 2)
        self.assertEqual(e.rollback_log, [])

        while e.phase != "done":
            e.drive_begin_collect()
            e.drive_publish()
        self.assertTrue(e.snapshot()["matches_reference"])

    def test_reset_restores_initial_state(self):
        e = make_engine()
        e.drive_begin_collect()
        e.drive_publish()
        self.assertGreater(e.checkpoints[-1].version, 0)
        e.reset()
        snap = e.snapshot()
        self.assertEqual(snap["phase"], "idle")
        self.assertEqual(snap["latest_version"], 0)
        self.assertEqual(snap["paused_workers"], [])
        self.assertEqual(snap["rollback_log"], [])
        for w in snap["workers"]:
            self.assertEqual(w["cursor"], 0)
            self.assertEqual(w["weights"], [0.0, 0.0, 0.0])

    def test_pause_resume_idempotent_responses(self):
        e = make_engine()
        self.assertTrue(e.pause_worker(0)["ok"])
        self.assertFalse(e.pause_worker(0)["ok"])
        self.assertTrue(e.resume_worker(0)["ok"])
        self.assertFalse(e.resume_worker(0)["ok"])


class EndToEndThreadTests(unittest.TestCase):
    def test_e2e_failure_and_recovery_via_runner_thread(self):
        e = make_engine(compute_delay=0.02, collect_timeout=0.4, step_gap=0.01)
        e.arm_pause_before_next(3)
        e.start()
        # 等第一次回滚发生
        deadline = time.time() + 8
        while time.time() < deadline and not e.rollback_log:
            time.sleep(0.02)
        self.assertTrue(e.rollback_log)
        e.resume_worker(3)
        e.wait_until_done(timeout=20)
        snap = e.snapshot()
        self.assertEqual(snap["phase"], "done")
        self.assertTrue(snap["matches_reference"])
        self.assertEqual(snap["latest_version"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
