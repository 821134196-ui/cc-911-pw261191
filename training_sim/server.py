"""训练模拟器的 HTTP 服务与静态页面托管（纯标准库）。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import TrainingEngine

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"


def build_handler(engine: TrainingEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # 静默默认访问日志
            pass

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                self.send_error(404)
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            if not length:
                return {}
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return {}

        # -- GET -------------------------------------------------------
        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_file(WEB_ROOT / "index.html", "text/html; charset=utf-8")
            elif path == "/api/state":
                self._send_json(engine.snapshot())
            else:
                self.send_error(404)

        # -- POST ------------------------------------------------------
        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._body()
            wid = body.get("worker_id")

            if path == "/api/start":
                engine.start()
            elif path == "/api/reset":
                engine.reset()
            elif path == "/api/abort":
                result = engine.abort_step()
                if not result.get("ok"):
                    self._send_json(result, status=409)
                    return
            elif path == "/api/scale":
                result = engine.set_time_scale(float(body.get("scale", 1.0)))
                self._send_json(result)
                return
            elif path == "/api/pause":
                result = engine.pause_worker(int(wid))
                if not result.get("ok"):
                    self._send_json(result, status=409)
                    return
            elif path == "/api/resume":
                result = engine.resume_worker(int(wid))
                if not result.get("ok"):
                    self._send_json(result, status=409)
                    return
            elif path == "/api/arm":
                when = body.get("when", "before")
                if when == "before":
                    result = engine.arm_pause_before_next(int(wid))
                else:
                    result = engine.arm_pause_after_next(int(wid))
                if not result.get("ok"):
                    self._send_json(result, status=409)
                    return
            else:
                self.send_error(404)
                return
            self._send_json(engine.snapshot())

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000, **engine_kwargs) -> None:
    engine = TrainingEngine(**engine_kwargs)
    httpd = ThreadingHTTPServer((host, port), build_handler(engine))
    # engine 实例挂到 server 上，便于测试访问
    httpd.engine = engine  # type: ignore[attr-defined]
    print(f"多 worker 训练模拟器已启动: http://{host}:{port}")
    print("按 Ctrl+C 退出")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        engine.stop()
        httpd.shutdown()


def make_server(host: str = "127.0.0.1", port: int = 0, **engine_kwargs) -> ThreadingHTTPServer:
    """测试用：绑定随机端口并立即返回（不阻塞）。"""
    engine = TrainingEngine(**engine_kwargs)
    httpd = ThreadingHTTPServer((host, port), build_handler(engine))
    httpd.engine = engine  # type: ignore[attr-defined]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
