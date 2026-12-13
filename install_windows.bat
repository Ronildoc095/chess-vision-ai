@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/2] Criando ambiente virtual...
  python -m venv .venv
  if errorlevel 1 (
    echo Falha ao criar o ambiente virtual. Verifique se o Python esta instalado.
    pause
    exit /b 1
  )
)

echo [2/2] Instalando dependencias...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

echo.
echo Instalacao concluida.
echo Configure o arquivo .env e execute start_windows.bat
pause
