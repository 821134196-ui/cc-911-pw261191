#!/usr/bin/env python3
"""启动器：在 python -I 隔离模式下也能找到仓库内的 training_sim 包。

用法：
    python3 -I run.py                 # 启动 Web 界面，默认 127.0.0.1:8000
    python3 -I run.py --port 8123
    python3 -I run.py --test         # 运行全部引擎测试
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training_sim.server import serve  # noqa: E402


def main() -> None:
    args = sys.argv[1:]
    if "--test" in args:
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromName("tests.test_engine")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    host = "127.0.0.1"
    port = 8000
    workers = 4
    steps = 4
    for i, arg in enumerate(args):
        if arg == "--host" and i + 1 < len(args):
            host = args[i + 1]
        elif arg == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
        elif arg == "--workers" and i + 1 < len(args):
            workers = int(args[i + 1])
        elif arg == "--steps" and i + 1 < len(args):
            steps = int(args[i + 1])
    serve(host, port, num_workers=workers, total_steps=steps)


if __name__ == "__main__":
    main()
