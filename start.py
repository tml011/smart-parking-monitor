"""Быстрый запуск Smart Parking Monitor.

Можно запускать вручную (`python start.py`) или через `start.bat` на Windows.
При первом запуске скрипт создаёт `.venv-web`, устанавливает зависимости
и перезапускает себя уже внутри окружения.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
import webbrowser
from pathlib import Path

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, OSError):
    pass

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv-web"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQUIREMENTS = ROOT / "backend" / "requirements.txt"
DEMO_STORAGE = ROOT / "backend" / "storage" / "demo"
MIN_PYTHON = (3, 10)
DEFAULT_PORT = 8000


def in_project_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def run_checked(command: list[str]) -> bool:
    return subprocess.run(command, cwd=ROOT, check=False).returncode == 0


def bootstrap() -> None:
    """Создать окружение и зависимости, затем перезапустить скрипт в нём."""
    if sys.version_info < MIN_PYTHON:
        print(
            f"Нужен Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} или новее. "
            f"Сейчас запущен Python {sys.version.split()[0]}."
        )
        print("Скачать Python: https://www.python.org/downloads/")
        raise SystemExit(1)

    if in_project_venv():
        pass
    else:
        if not VENV_PY.is_file():
            print("Первый запуск: создаю виртуальное окружение .venv-web ...")
            try:
                venv.EnvBuilder(with_pip=True).create(VENV)
            except Exception as exc:  # noqa: BLE001 - показываем понятную ошибку
                print(f"Не удалось создать окружение: {exc}")
                raise SystemExit(1) from exc
        else:
            print("Использую существующее окружение .venv-web.")
            if not run_checked([str(VENV_PY), "-c", "import sys"]):
                print("Окружение .venv-web повреждено. Удалите папку .venv-web и запустите снова.")
                raise SystemExit(1)

        if not run_checked([str(VENV_PY), "-c", "import fastapi, uvicorn, PIL"]):
            print("Устанавливаю зависимости (нужен интернет) ...")
            if not run_checked(
                [
                    str(VENV_PY),
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-input",
                    "-r",
                    str(REQUIREMENTS),
                ]
            ):
                print("Не удалось установить зависимости. Проверьте интернет и повторите запуск.")
                raise SystemExit(1)
            if not run_checked([str(VENV_PY), "-c", "import fastapi, uvicorn, PIL"]):
                print("Зависимости установлены, но не импортируются. Удалите .venv-web и повторите запуск.")
                raise SystemExit(1)

        try:
            result = subprocess.run(
                [str(VENV_PY), str(ROOT / "start.py"), *sys.argv[1:]],
                cwd=ROOT,
                check=False,
            )
        except KeyboardInterrupt:
            raise SystemExit(0) from None
        raise SystemExit(result.returncode)

    # Уже внутри окружения: на случай, если requirements.txt обновили.
    if not run_checked([sys.executable, "-c", "import fastapi, uvicorn, PIL"]):
        print("Доустанавливаю зависимости ...")
        if not run_checked(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "-r",
                str(REQUIREMENTS),
            ]
        ):
            print("Не удалось установить зависимости.")
            raise SystemExit(1)


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base_url + "/api/v1/state", timeout=1.0) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    return False


def stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def choose_mode() -> str | None:
    print()
    print("=" * 66)
    print("  Smart Parking Monitor")
    print("=" * 66)
    print("  1 - Демонстрация (без движка: тестовые зоны, события и видео)")
    print("  2 - Сервер для подключения Rust-движка")
    print("  3 - Выход")
    print()
    while True:
        try:
            answer = input("Выберите режим [1]: ").strip() or "1"
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if answer == "1":
            return "demo"
        if answer == "2":
            return "server"
        if answer == "3":
            return None
        print("Введите 1, 2 или 3.")


def run(mode: str, host: str, port: int, *, open_browser: bool, video_duration: float) -> int:
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    base_url = f"http://{browser_host}:{port}"

    if not port_is_free(host, port):
        print(f"Порт {port} уже занят. Закройте другой запущенный экземпляр или укажите --port.")
        return 1

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if mode == "demo":
        DEMO_STORAGE.mkdir(parents=True, exist_ok=True)
        env["PARKING_STORAGE"] = str(DEMO_STORAGE)

    print(f"Запускаю сервер: {base_url}")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", host, "--port", str(port)],
        cwd=ROOT,
        env=env,
    )
    producer: subprocess.Popen | None = None
    try:
        if not wait_for_server(base_url, server):
            print("Сервер не запустился. Проверьте сообщения выше.")
            return 1

        if mode == "demo":
            print("Запускаю синтетический демо-поток ...")
            producer_command = [
                sys.executable,
                "-m",
                "backend.demo",
                "--live",
                "--replace-config",
                "--url",
                base_url,
            ]
            if video_duration > 0:
                producer_command += ["--video-duration", str(video_duration)]
            producer = subprocess.Popen(producer_command, cwd=ROOT, env=env)
            time.sleep(1.0)
            if producer.poll() is not None:
                print("Демо-поток завершился с ошибкой; сервер продолжает работу.")
                producer = None

        if open_browser:
            print(f"Открываю браузер: {base_url}")
            webbrowser.open(base_url)

        print()
        print("=" * 66)
        print(f"  Готово: {base_url}")
        print("  Остановка: Ctrl+C или закрытие этого окна.")
        print("=" * 66)
        print()

        code = server.wait()
        if code not in (0, None):
            print(f"Сервер завершился с кодом {code}.")
            return code
        return 0
    except KeyboardInterrupt:
        print("\nОстанавливаю ...")
        return 0
    finally:
        stop_process(producer)
        stop_process(server)


def main() -> int:
    bootstrap()

    argv = sys.argv[1:]
    if argv and argv[0] in {"demo", "server"}:
        argv = ["--mode", argv[0], *argv[1:]]

    parser = argparse.ArgumentParser(description="Запуск Smart Parking Monitor")
    parser.add_argument("--mode", choices=("demo", "server"), help="режим без интерактивного меню")
    parser.add_argument("--host", default="127.0.0.1", help="адрес сервера (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="порт сервера (по умолчанию 8000)")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    parser.add_argument(
        "--video-duration",
        type=float,
        default=110.0,
        help="длительность демо-видео для циклической синхронизации, сек (0 — без цикла)",
    )
    args = parser.parse_args(argv)

    mode = args.mode or choose_mode()
    if mode is None:
        return 0
    return run(
        mode,
        args.host,
        args.port,
        open_browser=not args.no_browser,
        video_duration=args.video_duration,
    )


if __name__ == "__main__":
    raise SystemExit(main())
