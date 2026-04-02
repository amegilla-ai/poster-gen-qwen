from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent / "logs"


def start_log(id: str):
    LOG_DIR.mkdir(exist_ok=True)
    log_file = LOG_DIR / f"{id}.log"
    if not log_file.exists():
        log_file.write_text(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} Pipeline {id} started.\n')
    summary_file = LOG_DIR / f"{id}.summary.log"
    summary_file.write_text(f'[{datetime.now().strftime("%H:%M:%S")}] Pipeline {id[:8]} started\n')


def log(id: str, message: str):
    log_file = LOG_DIR / f"{id}.log"
    with open(log_file, 'a') as f:
        f.write(f'{datetime.now()}: {message}\n')


def summary_log(id: str, message: str):
    """Write a short event to the summary log — shown in admin UI."""
    summary_file = LOG_DIR / f"{id}.summary.log"
    with open(summary_file, 'a') as f:
        f.write(f'[{datetime.now().strftime("%H:%M:%S")}] {message}\n')