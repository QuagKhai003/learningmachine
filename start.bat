@echo off
echo Dang khoi dong web app hoc tap tai http://localhost:8000 ...
start "" http://localhost:8000
python -m http.server 8000
