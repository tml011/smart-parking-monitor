"""Быстрый запуск Smart Parking Monitor.

Можно запускать вручную (`python start.py`) или через `start.bat` на Windows.
При первом запуске скрипт создаёт `.venv-web`, устанавливает зависимости
и перезапускает себя уже внутри окружения.
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
import webbrowser
from pathlib import Path
from urllib.parse import quote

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
DEMO_VIDEO_DIR = ROOT / "docs" / "demo"
ENGINE_DIR = ROOT / "engine"
ENGINE_EXE = ENGINE_DIR / "target" / "release" / ("engine.exe" if os.name == "nt" else "engine")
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


def demo_videos() -> list[str]:
    if not DEMO_VIDEO_DIR.is_dir():
        return []
    return sorted(path.name for path in DEMO_VIDEO_DIR.glob("*.mp4") if path.is_file())


def choose_demo_video(requested: str | None) -> str | None:
    videos = demo_videos()
    if not videos:
        print(f"В папке {DEMO_VIDEO_DIR} нет MP4-файлов.")
        return None
    if requested:
        candidate = Path(requested)
        if candidate.is_file():
            candidate = candidate.resolve()
            if candidate.parent != DEMO_VIDEO_DIR.resolve() or candidate.name not in videos:
                print(f"Для теста выберите видео из {DEMO_VIDEO_DIR}.")
                return None
            return candidate.name
        if requested in videos:
            return requested
        print(f"Видео «{requested}» не найдено. Доступны: {', '.join(videos)}")
        return None

    print("\nДоступные видео:")
    for index, name in enumerate(videos, 1):
        print(f"  {index}. {name}")
    while True:
        try:
            answer = input("Выберите видео [1]: ").strip() or "1"
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(videos):
            return videos[int(answer) - 1]
        print(f"Введите число от 1 до {len(videos)}.")


def server_is_up(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url + "/api/v1/state", timeout=2.0) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def prepare_engine_env() -> dict[str, str] | None:
    model = ROOT / "rust_dev" / "best_nms.onnx"
    manifest = ROOT / "rust_dev" / "model_manifest_latest.json"
    inference = ROOT / "rust_dev" / "inference.yaml"
    if not model.is_file() or not manifest.is_file() or not inference.is_file():
        print("Не найдены файлы движка в rust_dev/ (best_nms.onnx, model_manifest_latest.json, inference.yaml).")
        print("Скачайте модель из актуального релиза:")
        print("https://github.com/tml011/smart-parking-monitor/releases/latest")
        return None

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"{tool} не найден в PATH. Установите FFmpeg и добавьте его в PATH.")
            return None

    sources = [
        ENGINE_DIR / "Cargo.toml",
        ENGINE_DIR / "Cargo.lock",
        *ENGINE_DIR.glob("src/**/*.rs"),
    ]
    needs_build = not ENGINE_EXE.is_file() or any(
        source.is_file() and source.stat().st_mtime > ENGINE_EXE.stat().st_mtime
        for source in sources
    )
    if needs_build:
        cargo = shutil.which("cargo")
        if cargo is None:
            print("Движок не собран, а cargo не найден. Установите Rust: https://rustup.rs/")
            return None
        print("Собираю движок: cargo build --release ...")
        if subprocess.run([cargo, "build", "--release"], cwd=ENGINE_DIR).returncode != 0:
            print("Сборка движка завершилась с ошибкой.")
            return None

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if os.name == "nt":
        candidates = sorted(
            (ROOT / "tools").glob("onnxruntime-*/onnxruntime-win-x64-*/lib/onnxruntime.dll")
        )
        if candidates:
            env["ORT_DYLIB_PATH"] = str(candidates[0])
        elif "ORT_DYLIB_PATH" not in env:
            print("Не найден ONNX Runtime DLL в tools/onnxruntime-*.")
            print("Укажите путь к onnxruntime.dll в переменной ORT_DYLIB_PATH.")
            return None
    return env


def run_engine(
    host: str,
    port: int,
    *,
    open_browser: bool,
    video: str | None,
    fast: bool,
) -> int:
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    base_url = f"http://{browser_host}:{port}"

    selected = choose_demo_video(video)
    if selected is None:
        return 1
    env = prepare_engine_env()
    if env is None:
        return 1

    server: subprocess.Popen | None = None
    if not server_is_up(base_url):
        if not port_is_free(host, port):
            print(f"Порт {port} занят, но сервер не отвечает. Закройте другой процесс.")
            return 1
        print(f"Сервер не запущен. Запускаю {base_url} ...")
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", host, "--port", str(port)],
            cwd=ROOT,
            env=env,
        )
        if not wait_for_server(base_url, server):
            print("Сервер не запустился.")
            stop_process(server)
            return 1
    else:
        print(f"Использую запущенный сервер: {base_url}")

    if open_browser:
        webbrowser.open(f"{base_url}/?video={quote(selected)}")

    command = [str(ENGINE_EXE), "--source", str(DEMO_VIDEO_DIR / selected), "--server", base_url]
    if not fast:
        command.append("--realtime")
    print()
    print(f"Видео:  {selected}")
    print("Режим:  " + ("ускоренный" if fast else "реальное время"))
    print(f"Движок: {ENGINE_EXE}")
    print()

    engine = subprocess.Popen(command, cwd=ENGINE_DIR, env=env)
    try:
        code = engine.wait()
    except KeyboardInterrupt:
        print("\nОстанавливаю движок ...")
        stop_process(engine)
        code = 0

    if code == 0:
        print(f"\nГотово. Журнал: {base_url}")
    else:
        print(f"\nДвижок завершился с кодом {code}.")

    if server is not None:
        print("\nСервер оставлен запущенным. Ctrl+C — остановить сервер.")
        try:
            while server.poll() is None:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nОстанавливаю сервер ...")
        finally:
            stop_process(server)
    return code


def choose_mode() -> str | None:
    print()
    print("=" * 66)
    print("  Smart Parking Monitor")
    print("=" * 66)
    print("  1 - Демонстрация (без движка: тестовые зоны, события и видео)")
    print("  2 - Сервер для подключения Rust-движка")
    print("  3 - Тест Rust-движка на выбранном видео")
    print("  4 - Выход")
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
            return "engine"
        if answer == "4":
            return None
        print("Введите 1, 2, 3 или 4.")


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
    if argv and argv[0] in {"demo", "server", "engine"}:
        argv = ["--mode", argv[0], *argv[1:]]

    # Удобные сокращения для start_engine.bat: `fast` и имя видео без флагов.
    normalized = []
    video_value = False
    for arg in argv:
        if video_value:
            normalized.append(arg)
            video_value = False
        elif arg == "--video":
            normalized.append(arg)
            video_value = True
        elif arg.lower() == "fast":
            normalized.append("--fast")
        elif arg.lower().endswith(".mp4"):
            normalized.extend(["--video", arg])
        else:
            normalized.append(arg)
    argv = normalized

    parser = argparse.ArgumentParser(description="Запуск Smart Parking Monitor")
    parser.add_argument("--mode", choices=("demo", "server", "engine"), help="режим без интерактивного меню")
    parser.add_argument("--host", default="127.0.0.1", help="адрес сервера (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="порт сервера (по умолчанию 8000)")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    parser.add_argument("--video", help="имя видео из docs/demo для режима engine")
    parser.add_argument("--fast", action="store_true", help="ускоренный прогон движка без реального времени")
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
    if mode == "engine":
        return run_engine(
            args.host,
            args.port,
            open_browser=not args.no_browser,
            video=args.video,
            fast=args.fast,
        )
    return run(
        mode,
        args.host,
        args.port,
        open_browser=not args.no_browser,
        video_duration=args.video_duration,
    )


if __name__ == "__main__":
    raise SystemExit(main())
