param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$InputPaths
)

$ErrorActionPreference = 'Stop'
$guiPaths = @(
    foreach ($inputPath in $InputPaths) {
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($inputPath)
    }
)
$guiArgs = @('run', '-n', 'pytorch', '--no-capture-output', 'python', '-m', 'paper_counter.gui')
Push-Location -LiteralPath $PSScriptRoot
try {
    & conda @guiArgs @guiPaths
    $guiExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $guiExitCode
