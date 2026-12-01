[CmdletBinding()]
param(
    [ValidateSet('check', 'pilot', 'formal')]
    [string]$Mode = 'check',
    [ValidateSet('A', 'B', 'C', 'D')]
    [string]$Member = 'A',
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,
    [string]$Output = '',
    [switch]$KeepServer,
    [switch]$Plan
)
$ErrorActionPreference = 'Stop'
$runnerArgs = @('-u', (Join-Path $PSScriptRoot 'run_experiment.py'), '--mode', $Mode, '--member', $Member, '--port', "$Port")
if ($Output) { $runnerArgs += @('--output', $Output) }
if ($KeepServer) { $runnerArgs += '--keep-server' }
if ($Plan) { $runnerArgs += '--plan' }
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3 @runnerArgs
}
elseif (Get-Command python.exe -ErrorAction SilentlyContinue) {
    & python.exe @runnerArgs
}
else { throw 'Python 3.10+ is required. Install Python or run with an existing Python executable.' }
exit $LASTEXITCODE
