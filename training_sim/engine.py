"""训练引擎：多 worker 同步分片、屏障检查点发布与回滚。

设计要点
========
* 数据：一维线性玩具数据集 y = X·w* + b* + 小噪声，按行均分给各 worker，
  每个 worker 只持有自己的分片；权重是各 worker 上的同构副本。
* 一步训练：每个 worker 对当前 batch（batch_size 行）算一次局部 MSE 梯度，
  调度器收齐全部 worker 的分片更新后做全局平均，再统一应用到各副本。
* 检查点（版本）只在**一步内所有 worker 的分片都就绪**时才公布；
  任一分片缺失（暂停 / 超时中止）→ 整步丢弃，权重与数据位置全部退回上一个
  完整版本，之后从该位置重试。
* 暂停可以发生在“发布前”（worker 不交分片 → 触发回滚）和“发布后”
  （worker 带着已公布的新检查点暂停，恢复后从下一数据位置继续）。
* 数学完全确定（无随机训练步），因此参考训练（无故障单线程跑一遍）的
  数据位置和最终权重可以作为对照基准。

线程模型：一个 runner 线程负责状态机推进，每个 worker 用短生命周期线程
模拟分片计算耗时；所有共享状态都在 ``self._lock`` 内修改。
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class Shard:
    """单个 worker 在一步内提交的分片更新。"""

    worker_id: int
    step: int
    # 提交前该 worker 已消费到的数据位置（下一行索引）
    cursor_before: int
    # 本 batch 覆盖的数据行区间 [range_start, range_end)
    range_start: int
    range_end: int
    # 局部梯度（与权重同维度）和偏置梯度
    grad_w: list[float]
    grad_b: float
    loss: float


@dataclass
class Checkpoint:
    """一个完整检查点版本：某一步所有 worker 分片收齐后公布。"""

    version: int
    step: int
    weights: list[float]
    bias: float
    cursors: dict[int, int]
    shards: dict[int, Shard]
    created_at: float


# ---------------------------------------------------------------------------
# 引擎
# ---------------------------------------------------------------------------


class TrainingEngine:
    # runner tick 间隔（秒）
    TICK = 0.05
    # 公布检查点后、下一步开始前的窗口长度（秒）——“发布后暂停”窗口
    PUBLISH_GAP = 0.9

    def __init__(
        self,
        num_workers: int = 4,
        rows_per_worker: int = 8,
        num_features: int = 3,
        batch_size: int = 2,
        total_steps: int = 4,
        lr: float = 0.1,
        compute_delay: float = 0.35,
        collect_timeout: float = 2.5,
        step_gap: float = 0.35,
        time_scale: float = 1.0,
    ) -> None:
        self.num_workers = num_workers
        self.rows_per_worker = rows_per_worker
        self.num_features = num_features
        self.batch_size = batch_size
        self.total_steps = total_steps
        self.lr = lr
        self.compute_delay = compute_delay
        self.collect_timeout = collect_timeout
        self.step_gap = step_gap
        self.time_scale = max(time_scale, 0.05)

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._build_dataset()

        # 各 worker 的权重副本与数据位置
        self.worker_weights: dict[int, list[float]] = {
            wid: list(self.w0) for wid in self.worker_ids
        }
        self.worker_bias: dict[int, float] = {wid: self.b0 for wid in self.worker_ids}
        self.cursors: dict[int, int] = {wid: 0 for wid in self.worker_ids}

        # 运行期状态
        self.phase: str = "idle"          # idle | collecting | published_gap | done | failed
        self.current_step: int = 0
        self.pending_shards: dict[int, Shard] = {}
        self.deadline: Optional[float] = None
        self.gap_until: Optional[float] = None
        self.paused: set[int] = set()
        self.arm_pre_pause: set[int] = set()     # 下次收集开始前自动暂停
        self.arm_post_pause: set[int] = set()    # 下次检查点公布后自动暂停
        self.generation: int = 0                 # 代次：回滚/重置后旧线程作废
        self.checkpoints: list[Checkpoint] = []
        self.rollback_log: list[dict] = []
        self.events: list[dict] = []
        self._seq = 0
        self.started_at: Optional[float] = None

        # v0：初始完整检查点（保证“退回上一个完整版本”总有版本可退）
        v0 = Checkpoint(
            version=0,
            step=0,
            weights=list(self.w0),
            bias=self.b0,
            cursors=dict(self.cursors),
            shards={},
            created_at=time.time(),
        )
        self.checkpoints.append(v0)

        # 无故障参考训练（对照基准）
        self.ref_weights, self.ref_bias, self.ref_cursors = self._run_reference()
        self.ref_final_loss = self._avg_loss(self.ref_weights, self.ref_bias)

    # ------------------------------------------------------------------
    # 数据集与参考训练
    # ------------------------------------------------------------------

    def _build_dataset(self) -> None:
        """确定性构造玩具数据集并按 worker 切分。"""
        rng_state = 20261127

        def rand() -> float:
            # LCG，纯确定，避免依赖全局 random 状态
            nonlocal rng_state
            rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
            return rng_state / 0x7FFFFFFF

        nf = self.num_features
        self.true_w = [0.9 - 0.2 * j for j in range(nf)]
        self.true_b = 0.4
        self.w0 = [0.0] * nf
        self.b0 = 0.0

        self.worker_ids = list(range(self.num_workers))
        # 每 worker 一份分片，行号全局唯一，互不重叠
        self.shards_data: dict[int, list[tuple[list[float], float]]] = {}
        for wid in self.worker_ids:
            rows: list[tuple[list[float], float]] = []
            for _ in range(self.rows_per_worker):
                x = [round(rand() * 2.0 - 1.0, 6) for _ in range(nf)]
                noise = (rand() - 0.5) * 0.02
                y = round(sum(xj * wj for xj, wj in zip(x, self.true_w)) + self.true_b + noise, 6)
                rows.append((x, y))
            self.shards_data[wid] = rows

    def _grad_on_batch(
        self, wid: int, w: list[float], b: float, cursor: int
    ) -> tuple[list[float], float, float, int, int]:
        """对 worker wid 的下一个 batch 算 MSE 梯度（纯函数，无锁）。"""
        rows = self.shards_data[wid]
        end = min(cursor + self.batch_size, len(rows))
        start = cursor
        grad_w = [0.0] * self.num_features
        grad_b = 0.0
        loss = 0.0
        n = end - start
        for i in range(start, end):
            x, y = rows[i]
            pred = b + sum(xj * wj for xj, wj in zip(x, w))
            err = pred - y
            loss += err * err
            for j, xj in enumerate(x):
                grad_w[j] += 2.0 * err * xj / n
            grad_b += 2.0 * err / n
        loss /= n
        return grad_w, grad_b, loss, start, end

    def _avg_loss(self, w: list[float], b: float) -> float:
        total = 0.0
        count = 0
        for wid in self.worker_ids:
            for x, y in self.shards_data[wid]:
                pred = b + sum(xj * wj for xj, wj in zip(x, w))
                total += (pred - y) ** 2
                count += 1
        return total / count

    def _run_reference(self) -> tuple[list[float], float, dict[int, int]]:
        """无故障参考训练：单线程按相同数学过程跑 total_steps 步。"""
        w = list(self.w0)
        b = self.b0
        cursors = {wid: 0 for wid in self.worker_ids}
        for _ in range(self.total_steps):
            agg_gw = [0.0] * self.num_features
            agg_gb = 0.0
            for wid in self.worker_ids:
                gw, gb, _, _, end = self._grad_on_batch(wid, w, b, cursors[wid])
                cursors[wid] = end
                for j in range(self.num_features):
                    agg_gw[j] += gw[j]
                agg_gb += gb
            n = self.num_workers
            w = [wj - self.lr * g / n for wj, g in zip(w, agg_gw)]
            b = b - self.lr * agg_gb / n
        return w, b, cursors

    # ------------------------------------------------------------------
    # 事件与时间
    # ------------------------------------------------------------------

    def _log(self, kind: str, message: str, **extra) -> None:
        self._seq += 1
        evt = {
            "seq": self._seq,
            "t": round(time.time() - (self.started_at or time.time()), 3),
            "kind": kind,
            "message": message,
        }
        evt.update(extra)
        self.events.append(evt)
        # 只保留最近 200 条，避免长时间运行膨胀
        if len(self.events) > 200:
            self.events = self.events[-200:]

    def _delay(self, base: float) -> float:
        return base / self.time_scale

    # ------------------------------------------------------------------
    # runner 状态机
    # ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            if self.phase == "done":
                return
            self._stop.clear()
            self.started_at = time.time()
            self._thread = threading.Thread(target=self._run, name="engine-runner", daemon=True)
            self._thread.start()
            self._log("info", "训练启动")

    def _run(self) -> None:
        while not self._stop.is_set():
            action = False
            with self._lock:
                if self.phase == "idle":
                    if self.current_step < self.total_steps:
                        self._begin_collect_locked()
                        action = True
                elif self.phase == "collecting":
                    if len(self.pending_shards) == self.num_workers:
                        self._publish_locked()
                        action = True
                    elif self.deadline is not None and time.time() >= self.deadline:
                        missing = [w for w in self.worker_ids if w not in self.pending_shards]
                        self._rollback_locked(reason="timeout", missing=missing)
                        action = True
                elif self.phase == "published_gap":
                    if self.gap_until is not None and time.time() >= self.gap_until:
                        self.current_step += 1
                        if self.current_step >= self.total_steps:
                            self.phase = "done"
                            self._log("done", f"全部 {self.total_steps} 步训练完成")
                        else:
                            self.phase = "idle"
                            self._log("info", f"进入第 {self.current_step + 1} 步")
                        action = True
                elif self.phase in ("done", "failed"):
                    return
            if not action:
                time.sleep(self.TICK)

    # ------------------------------------------------------------------
    # 收集 / 公布 / 回滚
    # ------------------------------------------------------------------

    def _begin_collect_locked(self) -> None:
        """进入一步的分片收集阶段（调用时持锁）。"""
        self.generation += 1
        self.phase = "collecting"
        self.pending_shards = {}
        self.deadline = time.time() + self._delay(self.collect_timeout)
        step = self.current_step
        self._log("step", f"第 {step + 1}/{self.total_steps} 步开始：等待全部 worker 分片")

        for wid in self.worker_ids:
            if wid in self.arm_pre_pause:
                self.arm_pre_pause.discard(wid)
                self.paused.add(wid)
                self._log(
                    "pause",
                    f"worker {wid} 在分片提交前被暂停（持有 v{self.checkpoints[-1].version}）",
                    worker_id=wid,
                )
                continue
            self._spawn_worker_locked(wid, self.generation, step)

    def _spawn_worker_locked(self, wid: int, generation: int, step: int) -> None:
        w = list(self.worker_weights[wid])
        b = self.worker_bias[wid]
        cursor = self.cursors[wid]
        delay = self._delay(self.compute_delay) * (1.0 + 0.25 * wid)
        t = threading.Thread(
            target=self._worker_task,
            args=(wid, generation, step, w, b, cursor, delay),
            name=f"worker-{wid}-s{step}",
            daemon=True,
        )
        t.start()

    def _worker_task(
        self,
        wid: int,
        generation: int,
        step: int,
        w: list[float],
        b: float,
        cursor: int,
        delay: float,
    ) -> None:
        # 模拟分片计算耗时（锁外，不阻塞其他 worker）
        time.sleep(delay)
        gw, gb, loss, start, end = self._grad_on_batch(wid, w, b, cursor)
        shard = Shard(
            worker_id=wid,
            step=step,
            cursor_before=cursor,
            range_start=start,
            range_end=end,
            grad_w=gw,
            grad_b=gb,
            loss=loss,
        )
        with self._lock:
            # 回滚 / 重置后旧代次的结果一律作废
            if generation != self.generation:
                return
            if self.phase != "collecting" or step != self.current_step:
                return
            if wid in self.paused or wid in self.pending_shards:
                return
            self.pending_shards[wid] = shard
            # 数据位置随分片一起推进；回滚时由检查点统一还原
            self.cursors[wid] = end
            self._log(
                "shard",
                f"worker {wid} 提交分片（数据行 {start}–{end - 1}），"
                f"已收 {len(self.pending_shards)}/{self.num_workers}",
                worker_id=wid,
            )
            self._cond.notify_all()

    def _publish_locked(self) -> None:
        """所有分片收齐：聚合更新并公布检查点（调用时持锁）。"""
        step = self.current_step
        n = self.num_workers
        agg_gw = [0.0] * self.num_features
        agg_gb = 0.0
        for wid in self.worker_ids:
            shard = self.pending_shards[wid]
            for j in range(self.num_features):
                agg_gw[j] += shard.grad_w[j]
            agg_gb += shard.grad_b

        # 各 worker 的权重副本始终一致，取任一副本作为更新基准
        base_w = list(self.worker_weights[self.worker_ids[0]])
        base_b = self.worker_bias[self.worker_ids[0]]
        new_w = [base_w[j] - self.lr * agg_gw[j] / n for j in range(self.num_features)]
        new_b = base_b - self.lr * agg_gb / n

        for wid in self.worker_ids:
            self.worker_weights[wid] = list(new_w)
            self.worker_bias[wid] = new_b

        cp = Checkpoint(
            version=self.checkpoints[-1].version + 1,
            step=step + 1,
            weights=list(new_w),
            bias=new_b,
            cursors=dict(self.cursors),
            shards=dict(self.pending_shards),
            created_at=time.time(),
        )
        self.checkpoints.append(cp)
        self.pending_shards = {}
        self.deadline = None
        self.phase = "published_gap"
        self.gap_until = time.time() + self._delay(self.PUBLISH_GAP + self.step_gap)
        self._log(
            "publish",
            f"✔ 第 {step + 1} 步全部分片就绪，公布检查点 v{cp.version}（屏障通过）",
            version=cp.version,
        )

        # “发布后暂停”：worker 带着新检查点停在下一步之前
        for wid in list(self.arm_post_pause):
            self.arm_post_pause.discard(wid)
            self.paused.add(wid)
            self._log(
                "pause",
                f"worker {wid} 在检查点 v{cp.version} 公布后暂停（恢复后从数据位置 "
                f"{self.cursors[wid]} 继续）",
                worker_id=wid,
            )

    def _rollback_locked(self, reason: str, missing: list[int]) -> None:
        """分片未齐：整步丢弃，退回上一个完整检查点（调用时持锁）。"""
        self.generation += 1  # 让仍在计算的旧 worker 线程结果作废
        good = self.checkpoints[-1]
        for wid in self.worker_ids:
            self.worker_weights[wid] = list(good.weights)
            self.worker_bias[wid] = good.bias
            self.cursors[wid] = good.cursors[wid]
        entry = {
            "at_step": self.current_step + 1,
            "reason": reason,
            "missing_workers": missing,
            "received_shards": sorted(self.pending_shards.keys()),
            "restored_version": good.version,
            "t": round(time.time() - (self.started_at or time.time()), 3),
        }
        self.rollback_log.append(entry)
        self._log(
            "rollback",
            f"✖ 第 {self.current_step + 1} 步分片不齐（缺 worker {missing}），"
            f"丢弃本步并回滚到检查点 v{good.version}：权重与数据位置全部还原",
            **entry,
        )
        self.pending_shards = {}
        self.deadline = None
        self.phase = "idle"

    # ------------------------------------------------------------------
    # 对外控制 API（均在锁内执行，可被 HTTP 线程或测试直接调用）
    # ------------------------------------------------------------------

    def pause_worker(self, wid: int) -> dict:
        with self._lock:
            if wid not in self.worker_ids:
                return {"ok": False, "error": f"未知 worker {wid}"}
            if wid in self.paused:
                return {"ok": False, "error": f"worker {wid} 已处于暂停状态"}
            self.paused.add(wid)
            if self.phase == "collecting" and wid not in self.pending_shards:
                # 发布前暂停：该 worker 本步不会再交分片，等待超时/手动中止
                self._log(
                    "pause",
                    f"worker {wid} 在发布前暂停：本步将缺少它的分片",
                    worker_id=wid,
                )
            elif self.phase == "published_gap":
                self._log(
                    "pause",
                    f"worker {wid} 在发布后暂停：持有 v{self.checkpoints[-1].version}，"
                    f"恢复后从数据位置 {self.cursors[wid]} 继续",
                    worker_id=wid,
                )
            else:
                self._log("pause", f"worker {wid} 已暂停", worker_id=wid)
            return {"ok": True}

    def resume_worker(self, wid: int) -> dict:
        with self._lock:
            if wid not in self.worker_ids:
                return {"ok": False, "error": f"未知 worker {wid}"}
            if wid not in self.paused:
                return {"ok": False, "error": f"worker {wid} 并未暂停"}
            self.paused.discard(wid)
            # 收集阶段恢复：若本步尚在等待且该 worker 未交分片，立即补算
            if (
                self.phase == "collecting"
                and wid not in self.pending_shards
                and self.current_step < self.total_steps
            ):
                gen = self.generation
                step = self.current_step
                self._spawn_worker_locked(wid, gen, step)
                self._log(
                    "resume",
                    f"worker {wid} 恢复并补交第 {step + 1} 步分片",
                    worker_id=wid,
                )
            else:
                self._log(
                    "resume",
                    f"worker {wid} 恢复，将从数据位置 {self.cursors[wid]} 参与后续训练",
                    worker_id=wid,
                )
            self._cond.notify_all()
            return {"ok": True}

    def arm_pause_before_next(self, wid: int) -> dict:
        """预置：下一次收集开始时，该 worker 在提交分片前暂停。"""
        with self._lock:
            if wid not in self.worker_ids:
                return {"ok": False, "error": f"未知 worker {wid}"}
            self.arm_pre_pause.add(wid)
            self._log("arm", f"已预置：worker {wid} 将在下一个检查点发布前暂停", worker_id=wid)
            return {"ok": True}

    def arm_pause_after_next(self, wid: int) -> dict:
        """预置：下一个检查点公布后，该 worker 立即暂停。"""
        with self._lock:
            if wid not in self.worker_ids:
                return {"ok": False, "error": f"未知 worker {wid}"}
            self.arm_post_pause.add(wid)
            self._log("arm", f"已预置：worker {wid} 将在下一个检查点发布后暂停", worker_id=wid)
            return {"ok": True}

    def abort_step(self) -> dict:
        """手动中止当前步（模拟故障）：立即按“分片不齐”回滚。"""
        with self._lock:
            if self.phase != "collecting":
                return {"ok": False, "error": "当前没有进行中的收集阶段"}
            missing = [w for w in self.worker_ids if w not in self.pending_shards]
            self._rollback_locked(reason="manual_abort", missing=missing)
            return {"ok": True}

    def set_time_scale(self, scale: float) -> dict:
        with self._lock:
            self.time_scale = max(float(scale), 0.05)
            self._log("info", f"时间倍率调整为 {self.time_scale:g}x")
            return {"ok": True, "time_scale": self.time_scale}

    def reset(self) -> dict:
        with self._lock:
            old_thread = self._thread
            self._stop.set()
            self.generation += 1
        # 在锁外等待旧 runner 退出，避免它操作重置后的状态
        if old_thread is not None:
            old_thread.join(timeout=2.0)
        with self._lock:
            self.phase = "idle"
            self.current_step = 0
            self.pending_shards = {}
            self.deadline = None
            self.gap_until = None
            self.paused.clear()
            self.arm_pre_pause.clear()
            self.arm_post_pause.clear()
            self.worker_weights = {wid: list(self.w0) for wid in self.worker_ids}
            self.worker_bias = {wid: self.b0 for wid in self.worker_ids}
            self.cursors = {wid: 0 for wid in self.worker_ids}
            self.rollback_log = []
            self.events = []
            self._seq = 0
            self.checkpoints = [
                Checkpoint(0, 0, list(self.w0), self.b0, {wid: 0 for wid in self.worker_ids}, {}, time.time())
            ]
            self.started_at = None
            self._stop.clear()
            self._thread = None
            self._log("info", "模拟器已重置到初始状态")
            return {"ok": True}

    def stop(self) -> None:
        with self._lock:
            self._stop.set()

    # ------------------------------------------------------------------
    # 测试用同步驱动（无真实延迟，不启动 runner 线程）
    # ------------------------------------------------------------------

    def drive_begin_collect(self) -> None:
        """测试入口：同步开启一步收集，并立即结算延迟为 0 的 worker 分片。"""
        with self._lock:
            old_delay = self.compute_delay
            self.compute_delay = 0.0
            self._begin_collect_locked()
            self.compute_delay = old_delay
        # 让 worker 线程（sleep(0)）跑完
        deadline = time.time() + 2.0
        with self._cond:
            while time.time() < deadline:
                with self._lock:
                    if len(self.pending_shards) == self.num_workers - len(self.paused):
                        break
                self._cond.wait(timeout=0.02)

    def drive_publish(self) -> None:
        """测试入口：分片已齐时同步公布检查点。"""
        with self._lock:
            if self.phase == "collecting" and len(self.pending_shards) == self.num_workers:
                self._publish_locked()
                # 跳过发布窗口
                self.current_step += 1
                if self.current_step >= self.total_steps:
                    self.phase = "done"
                else:
                    self.phase = "idle"

    def drive_rollback(self, reason: str = "test_abort") -> None:
        """测试入口：把当前步按分片不齐回滚。"""
        with self._lock:
            if self.phase == "collecting":
                missing = [w for w in self.worker_ids if w not in self.pending_shards]
                self._rollback_locked(reason=reason, missing=missing)

    def wait_until_done(self, timeout: float = 30.0) -> None:
        with self._cond:
            end = time.time() + timeout
            while time.time() < end and self.phase != "done":
                self._cond.wait(timeout=0.1)

    # ------------------------------------------------------------------
    # 快照（供 UI / 测试读取）
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            latest = self.checkpoints[-1]
            ref_match = self.phase == "done" and all(
                math.isclose(self.worker_weights[w][j], self.ref_weights[j], abs_tol=1e-12)
                for w in self.worker_ids
                for j in range(self.num_features)
            ) and math.isclose(
                self.worker_bias[self.worker_ids[0]], self.ref_bias, abs_tol=1e-12
            )
            workers = []
            for wid in self.worker_ids:
                rows = self.shards_data[wid]
                cursor = self.cursors[wid]
                workers.append(
                    {
                        "worker_id": wid,
                        "paused": wid in self.paused,
                        "shard_submitted": wid in self.pending_shards,
                        "cursor": cursor,
                        "total_rows": len(rows),
                        "remaining": len(rows) - cursor,
                        "weights": [round(v, 6) for v in self.worker_weights[wid]],
                        "bias": round(self.worker_bias[wid], 6),
                        "shard": _shard_view(self.pending_shards.get(wid)),
                    }
                )
            return {
                "phase": self.phase,
                "current_step": self.current_step,
                "total_steps": self.total_steps,
                "num_workers": self.num_workers,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "time_scale": self.time_scale,
                "collect_timeout": self.collect_timeout,
                "deadline_in": (
                    round(max(self.deadline - time.time(), 0.0), 2)
                    if self.phase == "collecting" and self.deadline
                    else None
                ),
                "collected": len(self.pending_shards),
                "paused_workers": sorted(self.paused),
                "armed_pre": sorted(self.arm_pre_pause),
                "armed_post": sorted(self.arm_post_pause),
                "workers": workers,
                "checkpoints": [_checkpoint_view(cp) for cp in self.checkpoints],
                "latest_version": latest.version,
                "rollback_log": list(self.rollback_log),
                "reference": {
                    "weights": [round(v, 6) for v in self.ref_weights],
                    "bias": round(self.ref_bias, 6),
                    "cursors": dict(self.ref_cursors),
                    "final_loss": round(self.ref_final_loss, 6),
                },
                "current_loss": round(
                    self._avg_loss(
                        self.worker_weights[self.worker_ids[0]],
                        self.worker_bias[self.worker_ids[0]],
                    ),
                    6,
                ),
                "matches_reference": ref_match,
                "events": list(self.events[-60:]),
            }


def _shard_view(shard: Optional[Shard]) -> Optional[dict]:
    if shard is None:
        return None
    return {
        "worker_id": shard.worker_id,
        "step": shard.step,
        "range": [shard.range_start, shard.range_end],
        "loss": round(shard.loss, 6),
        "grad_w": [round(v, 6) for v in shard.grad_w],
        "grad_b": round(shard.grad_b, 6),
    }


def _checkpoint_view(cp: Checkpoint) -> dict:
    return {
        "version": cp.version,
        "step": cp.step,
        "weights": [round(v, 6) for v in cp.weights],
        "bias": round(cp.bias, 6),
        "cursors": dict(cp.cursors),
        "shard_ranges": {
            str(wid): [s.range_start, s.range_end] for wid, s in cp.shards.items()
        },
    }
