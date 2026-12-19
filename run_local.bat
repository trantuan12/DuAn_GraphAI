@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================================
echo   GraphAI Local Launcher (Neo4j Docker + Windows Python + Ollama)
echo ==================================================================

where docker >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [1/3] Don container graphai-dashboard cu ^(neu co^) de giai phong cong 8080...
    docker rm -f graphai-dashboard >nul 2>&1

    echo [2/3] Dong bo va khoi dong graphai-neo4j ^(docker-compose.yml^)...
    docker compose -p tang_2_graph_engine --env-file Tang_2_Graph_Engine/Task_2A/.env -f Tang_2_Graph_Engine/Task_2A/docker-compose.yml up -d
) else (
    echo [!] Khong thay lenh docker trong PATH - hay dam bao Docker Desktop dang bat graphai-neo4j.
)

if not defined GRAPHAI_PORT set GRAPHAI_PORT=8080
echo [3/3] Khoi chay Web Dashboard ^(FinHRM-GNN + Ollama tu .env^) tai http://localhost:%GRAPHAI_PORT% ...
".\.venv\Scripts\python.exe" run_dashboard.py %GRAPHAI_PORT%
pause
