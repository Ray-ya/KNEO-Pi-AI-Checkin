@echo off
chcp 65001 >nul
if "%BOARD_IP%"=="" set BOARD_IP=192.0.2.10
title AI來點名 · Web 控制台
echo Opening http://%BOARD_IP%:8000/ ...
start http://%BOARD_IP%:8000/