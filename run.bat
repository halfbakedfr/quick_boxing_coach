@echo off 
if not exist venv (
    echo Creating venv...
    python -m venv venv
)
call venv\Scripts\Activate
pip install -r requirements.txt
python coach.py
pause
