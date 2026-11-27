"""命令行入口：python -m training_sim [--host H] [--port P]"""

import argparse

from .server import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU 多 worker 训练模拟器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=4, help="worker 数量")
    parser.add_argument("--steps", type=int, default=4, help="训练总步数")
    args = parser.parse_args()
    serve(args.host, args.port, num_workers=args.workers, total_steps=args.steps)


if __name__ == "__main__":
    main()
