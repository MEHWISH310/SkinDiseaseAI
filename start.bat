@echo off

echo Activating virtual environment...
call venv\Scripts\activate

echo Starting Flask Backend...
start cmd /k python backend/app.py

timeout /t 3

echo Opening Frontend...
start frontend\index.html

echo All done 🚀
pause