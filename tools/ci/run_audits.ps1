# ForgeAI CI runner - MetaEditor CLI compile gate + optional audit execution.
#
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1
#   powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1 -SkipRun
#   powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1 -Terminal "C:\MT5\terminal64.exe"
#
# Stages:
#   1. Compile gate  : every ForgeAI program (*.mq5) must compile with 0 errors and 0 warnings.
#   2. Audit run     : (optional) launches the terminal once per suite and reads the summary
#                      line the harness writes to MQL5\Files\ForgeAI_Audit_Log.txt.
#
# Exit code: 0 = every stage passed, 1 = at least one failure (CI gate).

[CmdletBinding()]
param(
    [string]$MetaEditor = "",
    [string]$Terminal = "",
    [string]$Mql5Root = "",
    [string]$Symbol = "GOLD",
    [string]$Period = "M5",
    [int]$TimeoutSec = 600,
    [string]$ArtifactsDir = "",
    [switch]$SkipCompile,
    [switch]$SkipRun
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "== $Text" -ForegroundColor Cyan
}

function Resolve-Tool([string]$Explicit, [string]$ExeName, [string[]]$Candidates) {
    if ($Explicit -ne "") {
        if (-not (Test-Path $Explicit)) { throw "No existe '$Explicit'." }
        return (Resolve-Path $Explicit).Path
    }
    foreach ($c in $Candidates) {
        if ($c -and (Test-Path $c)) { return (Resolve-Path $c).Path }
    }
    return ""
}

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
if ($Mql5Root -eq "") {
    # tools/ci -> tools -> ForgeAI -> Include -> MQL5
    $Mql5Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
}
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$AuditDir    = Join-Path $Mql5Root "Scripts\ForgeAI_Audit"
$LogFile     = Join-Path $Mql5Root "Files\ForgeAI_Audit_Log.txt"

if ($ArtifactsDir -eq "") { $ArtifactsDir = Join-Path $ProjectRoot "artifacts\ci" }
New-Item -ItemType Directory -Force -Path $ArtifactsDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $ArtifactsDir "compile") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $ArtifactsDir "logs") | Out-Null

if (-not (Test-Path $AuditDir)) {
    Write-Host "WARN: no existe $AuditDir; se compilaran solo tests\ y examples\." -ForegroundColor Yellow
}

$MetaEditor = Resolve-Tool $MetaEditor "metaeditor64.exe" @(
    "$env:ProgramFiles\MetaTrader 5\metaeditor64.exe",
    "${env:ProgramFiles(x86)}\MetaTrader 5\metaeditor64.exe"
)
$Terminal = Resolve-Tool $Terminal "terminal64.exe" @(
    "$env:ProgramFiles\MetaTrader 5\terminal64.exe",
    "${env:ProgramFiles(x86)}\MetaTrader 5\terminal64.exe"
)

Write-Host "ForgeAI CI" -ForegroundColor Green
Write-Host "  MQL5 folder : $Mql5Root"
Write-Host "  MetaEditor  : $(if ($MetaEditor -ne '') { $MetaEditor } else { 'not found' })"
Write-Host "  Terminal    : $(if ($Terminal -ne '') { $Terminal } else { 'not found' })"
Write-Host "  Artifacts   : $ArtifactsDir"

$results = @()
$failed  = 0

# ---------------------------------------------------------------------------
# Stage 0: version consistency gate (ForgeAI.mqh is the source of truth)
# ---------------------------------------------------------------------------
Write-Step "Stage 0 - version gate"
$py = $null
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if ($pyCmd) { $py = $pyCmd.Source }
if (-not $py) {
    $fallback = Join-Path $env:ProgramFiles "Python39\python.exe"
    if (Test-Path $fallback) { $py = $fallback }
}
if (-not $py) {
    Write-Host "  python no encontrado: se omite el gate de version." -ForegroundColor Yellow
} else {
    $versionScript = Join-Path $PSScriptRoot "check_version.py"
    & $py $versionScript --root $ProjectRoot --quiet
    if ($LASTEXITCODE -ne 0) {
        $failed++
        Write-Host "  README/CHANGELOG/SECURITY/MCP no coinciden con ForgeAI.mqh" -ForegroundColor Red
    }
}

# ---------------------------------------------------------------------------
# Stage 1: compile gate
# ---------------------------------------------------------------------------
$targets = @()
$targets += Get-ChildItem -Path $AuditDir -Filter *.mq5 -File -ErrorAction SilentlyContinue
$targets += Get-ChildItem -Path (Join-Path $ProjectRoot "tests") -Filter *.mq5 -File -ErrorAction SilentlyContinue
$targets += Get-ChildItem -Path (Join-Path $ProjectRoot "examples") -Filter *.mq5 -File -ErrorAction SilentlyContinue
# Bench_Inference.mq5 lives only in Scripts\ForgeAI_Audit (the old tests\ alias was removed).
# Compile each program name once, so the progress count and summary.json stay stable.
$targets = @($targets | Sort-Object -Property BaseName -Unique)

if (-not $SkipCompile) {
    Write-Step "Stage 1 - compile gate ($($targets.Count) programs)"
    if ($MetaEditor -eq "") {
        Write-Host "MetaEditor no encontrado: define -MetaEditor o instala MetaTrader 5." -ForegroundColor Red
        $failed++
    } else {
        foreach ($f in $targets) {
            $logPath = [System.IO.Path]::ChangeExtension($f.FullName, ".log")
            if (Test-Path $logPath) { Remove-Item -Force $logPath }

            $p = Start-Process -FilePath $MetaEditor -Wait -PassThru -NoNewWindow `
                 -ArgumentList @("/compile:`"$($f.FullName)`"", "/log")

            $errors = -1; $warnings = -1
            if (Test-Path $logPath) {
                $text = Get-Content -Raw -Path $logPath
                $m = [regex]::Match($text, "(\d+)\s+errors?,\s*(\d+)\s+warnings?", "IgnoreCase")
                if ($m.Success) {
                    $errors   = [int]$m.Groups[1].Value
                    $warnings = [int]$m.Groups[2].Value
                }
                Copy-Item -Force $logPath (Join-Path (Join-Path $ArtifactsDir "compile") "$($f.BaseName).log")
                Remove-Item -Force $logPath
            }

            $ok = ($errors -eq 0 -and $warnings -eq 0)
            if (-not $ok) { $failed++ }

            $results += [pscustomobject]@{
                program  = $f.BaseName
                stage    = "compile"
                errors   = $errors
                warnings = $warnings
                passed   = 0
                failed   = $(if ($ok) { 0 } else { 1 })
                verdict  = $(if ($ok) { "OK" } else { "FAIL" })
            }

            $color = if ($ok) { "Green" } else { "Red" }
            Write-Host ("  {0,-32} errors={1} warnings={2} -> {3}" -f $f.BaseName, $errors, $warnings, $(if ($ok) { "OK" } else { "FAIL" })) -ForegroundColor $color
        }
    }
} else {
    Write-Host ""
    Write-Host "Stage 1 (compile) skipped." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Stage 2: run each suite and read the harness summary
# ---------------------------------------------------------------------------
function Invoke-Suite([string]$SuitePath) {
    $suite = [System.IO.Path]::GetFileNameWithoutExtension($SuitePath)

    # El terminal mantiene una instancia unica: usa una copia/instalacion dedicada.
    if ($null -ne (Get-Process -Name "terminal64" -ErrorAction SilentlyContinue)) {
        Write-Host "  terminal64.exe ya esta en ejecucion; cierra el terminal antes de -SkipRun:false." -ForegroundColor Red
        return [pscustomobject]@{ program = $suite; stage = "run"; errors = 0; warnings = 0; passed = 0; failed = 1; verdict = "BLOCKED" }
    }

    $ini = Join-Path $env:TEMP "forgeai_ci_$suite.ini"
    $body = @"
[Common]
Login=
[StartUp]
Symbol=$Symbol
Period=$Period
Script=ForgeAI_Audit\$suite
"@
    Set-Content -Path $ini -Value $body -Encoding ASCII

    if (Test-Path $LogFile) { Remove-Item -Force $LogFile }

    # MetaTrader is single-instance: /config: hands the request to the running
    # instance, so the process this runner spawns may exit while the real
    # terminal keeps running. Remember what was already alive and clean up
    # whatever appeared afterwards, otherwise suite 2 sees "terminal busy".
    $pidsBefore = @(Get-Process -Name "terminal64" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    $proc = Start-Process -FilePath $Terminal -PassThru -ArgumentList @("/config:`"$ini`"")
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $summary = $null
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 700
        if (Test-Path $LogFile) {
            $txt = Get-Content -Raw -Path $LogFile -ErrorAction SilentlyContinue
            if ($txt -and $txt -match "AUDIT SUMMARY") { $summary = $txt; break }
        }
        if ($proc.HasExited) { break }
    }
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Get-Process -Name "terminal64" -ErrorAction SilentlyContinue |
        Where-Object { $pidsBefore -notcontains $_.Id } |
        ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
    $settle = 0
    while ($settle -lt 20 -and $null -ne (Get-Process -Name "terminal64" -ErrorAction SilentlyContinue)) {
        Start-Sleep -Milliseconds 500
        $settle++
    }
    Remove-Item -Force $ini -ErrorAction SilentlyContinue

    if (-not $summary -and (Test-Path $LogFile)) {
        $late = Get-Content -Raw -Path $LogFile -ErrorAction SilentlyContinue
        if ($late -and $late -match "AUDIT SUMMARY") { $summary = $late }
    }

    if (-not $summary) {
        Write-Host "  $suite -> no summary (timeout or startup failure)" -ForegroundColor Red
        return [pscustomobject]@{ program = $suite; stage = "run"; errors = 0; warnings = 0; passed = 0; failed = 1; verdict = "NO-LOG" }
    }

    Copy-Item -Force $LogFile (Join-Path (Join-Path $ArtifactsDir "logs") "$suite.txt")
    $m = [regex]::Match($summary, "passed=(\d+) failed=(\d+) warnings=(\d+) => (\w+)")
    $p = 0; $fa = 0; $verdict = "UNKNOWN"
    if ($m.Success) {
        $p = [int]$m.Groups[1].Value
        $fa = [int]$m.Groups[2].Value
        $verdict = $m.Groups[4].Value
    }

    $color = if ($fa -eq 0 -and $m.Success) { "Green" } else { "Red" }
    Write-Host ("  {0,-32} passed={1} failed={2} -> {3}" -f $suite, $p, $fa, $verdict) -ForegroundColor $color

    return [pscustomobject]@{
        program = $suite; stage = "run"; errors = 0; warnings = 0
        passed = $p; failed = $fa; verdict = $verdict
    }
}

if (-not $SkipRun) {
    Write-Step "Stage 2 - audit suites"
    if ($Terminal -eq "") {
        Write-Host "terminal64.exe no encontrado: se omite Stage 2." -ForegroundColor Yellow
    } else {
        $terminalBusy = ($null -ne (Get-Process -Name "terminal64" -ErrorAction SilentlyContinue))
        $suites = @()
        if (-not $terminalBusy) {
            $suites = Get-ChildItem -Path $AuditDir -Filter "Audit*.mq5" -File -ErrorAction SilentlyContinue | Sort-Object Name
        } else {
            # Una sola vez, no una por suite: el problema es del entorno, no de cada programa.
            Write-Host "  terminal64.exe ya esta en ejecucion: Stage 2 necesita un terminal exclusivo." -ForegroundColor Yellow
            Write-Host "  Cierra MetaTrader 5 o usa -SkipRun. Las suites tambien pueden ejecutarse desde el propio terminal y quedan registradas en ForgeAI_Audit_Matrix.txt." -ForegroundColor Yellow
            $results += [pscustomobject]@{ program = "stage2"; stage = "run"; errors = 0; warnings = 0; passed = 0; failed = 1; verdict = "BLOCKED" }
            $failed++
        }
        foreach ($s in $suites) {
            $r = Invoke-Suite $s.FullName
            if ($r.failed -gt 0 -or $r.verdict -eq "NO-LOG" -or $r.verdict -eq "BLOCKED") { $failed++ }
            $results += $r
        }
    }
} else {
    Write-Host ""
    Write-Host "Stage 2 (run) skipped." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
$summaryPath = Join-Path $ArtifactsDir "summary.json"
# The harness appends one line per suite to MQL5\Files\ForgeAI_Audit_Matrix.txt.
# Record the LAST line of each suite: that is the evidence of the most recent
# execution, whatever machine ran it. History is kept in the file itself.
$MatrixFile = Join-Path $Mql5Root "Files\ForgeAI_Audit_Matrix.txt"
$matrix = @()
if (Test-Path -LiteralPath $MatrixFile) {
    $seen = @{}
    $lines = @(Get-Content -LiteralPath $MatrixFile)
    for ($i = $lines.Count - 1; $i -ge 0; $i--) {
        $m = [regex]::Match($lines[$i], "AUDIT SUMMARY \[(?<suite>[^\]]+)\] passed=(?<p>\d+) failed=(?<f>\d+) warnings=(?<w>\d+) => (?<v>\w+)")
        if (-not $m.Success) { continue }
        $name = $m.Groups["suite"].Value
        if ($seen.ContainsKey($name)) { continue }
        $seen[$name] = $true
        $matrix += [pscustomobject]@{
            suite    = $name
            passed   = [int]$m.Groups["p"].Value
            failed   = [int]$m.Groups["f"].Value
            warnings = [int]$m.Groups["w"].Value
            verdict  = $m.Groups["v"].Value
            line     = $lines[$i]
        }
    }
    $matrix = @($matrix | Sort-Object suite)
}

$summaryObject = [pscustomobject]@{
    generated = (Get-Date).ToString("s")
    results   = $results
    matrix    = $matrix
}
$summaryObject | ConvertTo-Json -Depth 5 | Set-Content -Path $summaryPath -Encoding UTF8

$totalPassed = ($results | Measure-Object -Property passed -Sum).Sum
$totalFailed = ($results | Measure-Object -Property failed -Sum).Sum

Write-Step "Summary"
Write-Host ("  programs/suites : {0}" -f $results.Count)
if ($null -ne $totalPassed) { Write-Host ("  checks passed   : {0}" -f [int]$totalPassed) }
if ($null -ne $totalFailed) { Write-Host ("  checks failed   : {0}" -f [int]$totalFailed) }
Write-Host ("  artifacts       : {0}" -f $summaryPath)
if ($matrix.Count -gt 0) {
    Write-Host ("  matrix          : {0} suites (last recorded line per suite)" -f $matrix.Count)
    foreach ($m in $matrix) {
        $color = if ($m.verdict -eq "OK") { "Green" } else { "Red" }
        Write-Host ("    {0,-34} passed={1,-4} failed={2,-3} warnings={3,-2} => {4}" -f $m.suite, $m.passed, $m.failed, $m.warnings, $m.verdict) -ForegroundColor $color
    }
} else {
    Write-Host ("  matrix          : no evidence file at {0}" -f $MatrixFile) -ForegroundColor Yellow
}

if ($failed -gt 0) {
    Write-Host "CI RESULT: FAIL" -ForegroundColor Red
    exit 1
}
Write-Host "CI RESULT: OK" -ForegroundColor Green
exit 0
