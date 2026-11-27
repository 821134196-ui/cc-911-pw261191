"""CPU 多 worker 训练模拟器（纯 Python 标准库，无第三方依赖）。"""

from .engine import Checkpoint, Shard, TrainingEngine

__all__ = ["Checkpoint", "Shard", "TrainingEngine"]
