@echo off
setlocal

set "TARGET_PORT=%~1"
if "%TARGET_PORT%"=="" set "TARGET_PORT=COM11"

set "SKETCH_DIR=%~dp0"
if "%SKETCH_DIR:~-1%"=="\" set "SKETCH_DIR=%SKETCH_DIR:~0,-1%"

set "FQBN=esp32:esp32:esp32p4:ChipVariant=prev3,PSRAM=enabled,FlashSize=16M,FlashMode=qio,FlashFreq=80,PartitionScheme=app3M_fat9M_16MB,UploadMode=default,UploadSpeed=921600"

set "ARDUINO_CLI=%LOCALAPPDATA%\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
if not exist "%ARDUINO_CLI%" (
    where arduino-cli >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] arduino-cli not found! Install Arduino IDE 2.x or add arduino-cli to PATH.
        exit /b 1
    )
    set "ARDUINO_CLI=arduino-cli"
)

echo ===========================================================================
echo   SNYPTR-TRANSLATOR: COMPILE ^& FLASH WAVESHARE ESP32-P4 3.5" (rev v1.3)
echo ===========================================================================
echo Port   : %TARGET_PORT%
echo Sketch : %SKETCH_DIR%
echo FQBN   : %FQBN%
echo.

echo [1/2] Compiling esp32p4_udp_translator.ino...
"%ARDUINO_CLI%" compile --fqbn "%FQBN%" "%SKETCH_DIR%"
if errorlevel 1 (
    echo [ERROR] Compilation failed!
    exit /b 1
)

echo.
echo [2/2] Flashing to %TARGET_PORT%...
"%ARDUINO_CLI%" upload -p "%TARGET_PORT%" --fqbn "%FQBN%" "%SKETCH_DIR%"
if errorlevel 1 (
    echo [ERROR] Upload failed! Check USB-UART CH343P cable and %TARGET_PORT%.
    exit /b 1
)

echo.
echo [SUCCESS] Waveshare ESP32-P4 flashed successfully!
echo Open serial monitor at 115200 baud on %TARGET_PORT% to inspect [DIAG] logs.
