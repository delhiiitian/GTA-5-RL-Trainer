@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo Removes the steps recorded in a VEHICLE from the shoot agent's demonstrations (models\v2\demos_shoot). A copy is kept as demos_shoot.before_clean.
echo STOP THE TRAINER FIRST and make sure D: has free space.
pause
python -m compute_brain.clean_demos --run models/v2 --mode shoot --drop-vehicle
pause
endlocal
