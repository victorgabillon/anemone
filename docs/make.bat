@echo off
pushd "%~dp0"
python -m sphinx -W --keep-going -b html -c . .. _build/html %SPHINXOPTS%
set "docs_exit_code=%errorlevel%"
popd
exit /b %docs_exit_code%
