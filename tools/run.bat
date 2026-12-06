@echo off
chcp 65001 >nul
cd /d "%~dp0.."

:menu
cls
echo ============================================================
echo   EVALUASI LIME vs GAMMA CORRECTION - MENU UTAMA
echo ============================================================
echo   1. Jalankan semua evaluasi (Gamma - LIME - Ringkasan - Plot)
echo   2. Pilih gambar tertentu (GUI + scrollbar)
echo   3. Keluar
echo ============================================================
set /p pilihan="Pilih menu (1/2/3): "

if "%pilihan%"=="1" goto semua
if "%pilihan%"=="2" goto pilih
if "%pilihan%"=="3" exit /b 0
goto menu

:semua
echo.
echo [1/4] Menjalankan Gamma Correction...
python src\gamma_correction.py
if errorlevel 1 goto gagal
pause

echo.
echo [2/4] Menjalankan LIME...
python src\lime.py
if errorlevel 1 goto gagal
pause

echo.
echo [3/4] Menyusun ringkasan perbandingan...
python src\experiment.py
if errorlevel 1 goto gagal
pause

echo.
echo [4/4] Membuat plot perbandingan...
python src\visualize.py
if errorlevel 1 goto gagal
pause

echo.
echo Semua tahap selesai. Hasil ada di folder results\.
pause
goto menu

:pilih
echo.
echo Membuka pemilih gambar (GUI)...
python tools\pilih_gambar.py
if errorlevel 1 goto gagal
goto menu

:gagal
echo.
echo Terjadi kesalahan. Periksa pesan di atas.
pause
goto menu
