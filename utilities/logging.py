from datetime import datetime
from pathlib import Path


def start_log(id:str):
    log_dir = Path(__file__).parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"{id}.log"
    if not log_file.exists():
        log_file.write_text(f'Pipeline {id} started.\n{datetime.now()}\n')
        print("New log file created.")
    else:
        print("Using existing log file.")

def log(id, message):
    log_dir = Path(__file__).parent.parent / "logs"
    log_file = log_dir / f"{id}.log"
    with open(log_file, 'a') as file:
        file.write(f'{datetime.now()}: {message}\n')
    #print(message)