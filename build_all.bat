@echo off
chcp 65001 >nul
setlocal
rem Teljes építés nulláról: image-ek, Ollama-modellek, adatbázis (TÖRLI a meglévőt, előtte mentés),
rem scraper-lánc, embedding, tudásgráf minden verziódátumra + ma, Leiden/metrikák, frontend.
rem Használat (a repó gyökeréből):  build_all.bat      vagy kérdés nélkül:  build_all.bat /y
rem Napló: data\snapshots\build_all.log  (a lépések teljes kimenete)

cd /d "%~dp0"
if not exist ".env" (echo HIBA: hiányzik a .env ^(POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB^) & exit /b 1)
for /f "usebackq eol=# tokens=1,* delims==" %%a in (".env") do set "%%a=%%b"
rem a PDF-ek nincsenek a repóban: a Nemzeti Jogszabálytárból kell letölteni őket (README, Adatok)
if not exist "data\afa\*.pdf" (echo HIBA: a data\afa mappában nincs PDF. A letöltés módja a README Adatok részében. & exit /b 1)
if not exist "data\szja\*.pdf" (echo HIBA: a data\szja mappában nincs PDF. A letöltés módja a README Adatok részében. & exit /b 1)

if /i not "%~1"=="/y" (
    echo Ez TÖRLI a teljes adatbázist ^(%POSTGRES_DB%^) és mindent újraépít; előtte mentés készül a data\snapshots mappába.
    set /p "OK=Folytatod? (igen/nem): "
)
if /i not "%~1"=="/y" if /i not "%OK%"=="igen" (echo Megszakítva. & exit /b 1)

if not exist "data\snapshots" mkdir "data\snapshots"
set "LOG=%CD%\data\snapshots\build_all.log"
set "STEP=%CD%\data\snapshots\build_all_step.log"
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmm"') do set "TS=%%t"
type nul > "%LOG%"
set "DB=docker exec szakdoga_db psql -v ON_ERROR_STOP=1 -q -U %POSTGRES_USER% -d %POSTGRES_DB%"

set "C=docker compose build"
call :run "Docker image-ek építése" || goto :fail
set "C=docker compose up -d db ollama"
call :run "db és ollama indítása" || goto :fail

echo [%time:~0,8%] Várakozás az adatbázisra...
set N=0
:waitdb
docker exec szakdoga_db pg_isready -U %POSTGRES_USER% -d %POSTGRES_DB% >nul 2>&1 && goto :dbok
set /a N+=1
if %N% geq 90 (echo HIBA: az adatbázis 3 perc alatt sem indult el. & exit /b 1)
timeout /t 2 /nobreak >nul
goto :waitdb
:dbok

set "C=docker exec szakdoga_ollama ollama pull gemma3:4b"
call :run "Ollama: gemma3:4b (generátor)" || goto :fail
set "C=docker exec szakdoga_ollama ollama pull qwen2.5:7b"
call :run "Ollama: qwen2.5:7b (bíró)" || goto :fail

set "C=docker exec szakdoga_db pg_dump -U %POSTGRES_USER% -d %POSTGRES_DB% -Fc -f /tmp/elotte.dump"
call :run "Mentés a törlés előtt" || goto :fail
set "C=docker cp szakdoga_db:/tmp/elotte.dump data\snapshots\db_full_%TS%_build_all_elott.dump"
call :run "Mentés másolása: data\snapshots\db_full_%TS%_build_all_elott.dump" || goto :fail

rem séma mindig fájlból (a § és az ékezetek miatt)
set "C=%DB% -c "DROP SCHEMA public CASCADE;" -c "CREATE SCHEMA public;""
call :run "Adatbázis ürítése" || goto :fail
set "C=docker cp database\schema.sql szakdoga_db:/tmp/schema.sql"
call :run "schema.sql másolása" || goto :fail
set "C=docker cp database\kg_schema.sql szakdoga_db:/tmp/kg_schema.sql"
call :run "kg_schema.sql másolása" || goto :fail
set "C=%DB% -f /tmp/schema.sql"
call :run "Alapséma" || goto :fail
set "C=%DB% -f /tmp/kg_schema.sql"
call :run "KG-séma" || goto :fail

for %%s in ("main.py" "parser.py" "gap_analysis.py" "reference_extractor.py" "reference_extractor.py --all-versions" "graph_analysis.py" "graph_analysis.py --all-versions" "chunker.py" "chunker.py --all-versions") do (
    set "C=docker compose run --rm -T scraper python %%~s"
    call :run "scraper %%~s" || goto :fail
)

set "C=docker compose run --rm -T embedder python embedder.py"
call :run "Embedding (e5-large, a GPU-n)" || goto :fail
set "C=%DB% -c "REINDEX INDEX idx_document_chunks_embedding;""
call :run "REINDEX" || goto :fail

rem tudásgráf minden verzióváltás napjára (historikus keresés), majd a mai napra
for /f "usebackq" %%d in (`docker exec szakdoga_db psql -At -U %POSTGRES_USER% -d %POSTGRES_DB% -c "SELECT DISTINCT valid_from FROM law_versions ORDER BY 1"`) do (
    set "C=docker compose run --rm -T embedder python /app/kg/build.py --date %%d"
    call :run "KG build %%d" || goto :fail
)
set "C=docker compose run --rm -T embedder python /app/kg/build.py"
call :run "KG build ma" || goto :fail

rem metrikák és Leiden-közösségek minden kész futásra
for /f "usebackq" %%i in (`docker exec szakdoga_db psql -At -U %POSTGRES_USER% -d %POSTGRES_DB% -c "SELECT id FROM kg_runs WHERE status = 'ready' ORDER BY id"`) do (
    set "C=docker compose run --rm -T embedder python /app/kg/analysis.py --run-id %%i"
    call :run "KG analysis, run %%i" || goto :fail
)

set "C=docker compose up -d --force-recreate frontend"
call :run "Frontend indítása" || goto :fail

echo.
echo KÉSZ. Felület: http://localhost:8501   Napló: %LOG%
>>"%LOG%" echo ===== KÉSZ  %date% %time%
exit /b 0

rem ---------------------------------------------------------------------------
rem a %C% parancs futtatása; nem nulla kilépési kód vagy hiba esetén
:run
echo [%time:~0,8%] %~1
>>"%LOG%" echo ===== %~1  %date% %time%
%C% > "%STEP%" 2>&1
set "RC=%errorlevel%"
type "%STEP%" >> "%LOG%"
if not "%RC%"=="0" exit /b 1
findstr /c:"Traceback" /c:"Hiba t" /c:"Hiba (" "%STEP%" >nul && exit /b 1
exit /b 0

:fail
echo.
echo HIBA a fenti lépésnél. A kimenet vége (teljes napló: %LOG%):
powershell -NoProfile -Command "Get-Content -Encoding UTF8 -Tail 30 '%STEP%'"
exit /b 1
