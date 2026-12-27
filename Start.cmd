@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "LOKY_MAX_CPU_COUNT=2"
set "PY=.venv-milestone\Scripts\python.exe"
if not exist "%PY%" (
    py -3.11 -m venv .venv-milestone || py -3.12 -m venv .venv-milestone || goto fail
)
if not exist ".venv-milestone\installed.ok" (
    "%PY%" -m pip install -r requirements-dev.txt || goto fail
    echo installed>".venv-milestone\installed.ok"
)
"%PY%" -m pip check || goto fail
"%PY%" -m ruff check --no-cache --exclude .venv-milestone . || goto fail
"%PY%" -m pytest -q -p no:cacheprovider || goto fail
"%PY%" -B verify_local.py --launch || goto fail
exit /b 0
:fail
echo Verification stopped. See the message above and the README.
pause
exit /b 1
