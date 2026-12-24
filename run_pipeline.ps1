param(
    [switch]$DryRun,
    [string]$RunMode = "v41",
    [switch]$ForceRerun,
    [switch]$SkipAux,
    [switch]$SkipScale,
    [string]$ResultsDir = "",
    [string]$BackupDir = "results_v40_backup"
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  SMART GRID SPARK v4 SUITE" -ForegroundColor Cyan
Write-Host "  DryRun=$($DryRun.IsPresent) | RunMode=$RunMode | ForceRerun=$($ForceRerun.IsPresent)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Resolve Java 11 (required for Spark 3.5.1 / Scala 2.12.18)
$JavaCandidates = @(
    "C:\Users\karan\.jdks\openjdk-11\PFiles64\Eclipse Adoptium\jdk-11.0.31.11-hotspot",
    "C:\Users\karan\.jdks\temurin-11",
    "C:\Program Files\Eclipse Adoptium\jdk-11*",
    "C:\Program Files\Java\jdk-11*"
)

$ResolvedJava = $null
foreach ($cand in $JavaCandidates) {
    if ($cand.Contains("*")) {
        $match = Get-ChildItem -Path $cand -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($match -and (Test-Path (Join-Path $match.FullName "bin\java.exe"))) {
            $ResolvedJava = $match.FullName
            break
        }
    } elseif (Test-Path (Join-Path $cand "bin\java.exe")) {
        $ResolvedJava = $cand
        break
    }
}

if (-not $ResolvedJava -and $env:JAVA_HOME -and (Test-Path (Join-Path $env:JAVA_HOME "bin\java.exe"))) {
    $ResolvedJava = $env:JAVA_HOME
    Write-Host "[WARN] JDK 11 candidate not found; falling back to JAVA_HOME=$ResolvedJava" -ForegroundColor Yellow
}

if (-not $ResolvedJava) {
    throw "No valid Java installation found. Extract OpenJDK 11 into C:\Users\karan\.jdks\openjdk-11."
}

$env:JAVA_HOME = $ResolvedJava
$env:Path = "$ResolvedJava\bin;" + $env:Path
$env:INTERACTIVE = "false"

# Resolve sbt (prefer locally extracted sbt-1.10.10 matching project/build.properties)
$SbtCandidates = @(
    "C:\Users\karan\.sbt-local\PFiles\sbt\bin\sbt.bat",
    "C:\Program Files (x86)\sbt\bin\sbt.bat",
    "C:\Program Files\sbt\bin\sbt.bat"
)
$ResolvedSbt = $null
foreach ($cand in $SbtCandidates) {
    if (Test-Path $cand) {
        $ResolvedSbt = $cand
        break
    }
}
if (-not $ResolvedSbt) {
    $cmdSbt = Get-Command sbt -ErrorAction SilentlyContinue
    if ($cmdSbt) { $ResolvedSbt = $cmdSbt.Source }
}
if (-not $ResolvedSbt) {
    throw "No valid sbt installation found."
}
Write-Host "Using sbt: $ResolvedSbt" -ForegroundColor Green

Write-Host "Using JAVA_HOME: $env:JAVA_HOME" -ForegroundColor Green
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& java -version 2>&1 | ForEach-Object { Write-Host "  $_" }
$ErrorActionPreference = $prevEap

# Check MongoDB service
Write-Host "`nChecking MongoDB service..." -ForegroundColor Yellow
$mongoService = Get-Service -Name "MongoDB" -ErrorAction SilentlyContinue
if ($mongoService -and $mongoService.Status -ne "Running") {
    Write-Host "Starting MongoDB service..." -ForegroundColor Yellow
    Start-Service -Name "MongoDB"
}
if ($mongoService) {
    Write-Host "MongoDB service status: $((Get-Service -Name 'MongoDB').Status)" -ForegroundColor Green
} else {
    Write-Host "[WARN] MongoDB Windows service not found; Spark/Python will skip cleanly if unreachable." -ForegroundColor Yellow
}

# Resolve results dir
if (-not $ResultsDir) {
    $ResultsDir = if ($DryRun) { "results_v41_dryrun" } else { "results" }
}
$DryFlag = if ($DryRun) { "true" } else { "false" }
$ForceFlag = if ($ForceRerun) { "true" } else { "false" }

function Invoke-SparkStage {
    param(
        [string]$StageMode,
        [string]$Master = "local[*]",
        [string]$ExtraForce = $ForceFlag,
        [string]$ExtraArgs = ""
    )
    $t0 = Get-Date
    Write-Host "`n>>> [SPARK] RUN_MODE=$StageMode | MASTER=$Master | DRY_RUN=$DryFlag | RESULTS_DIR=$ResultsDir" -ForegroundColor Cyan
    $argStr = "RUN_MODE=$StageMode MASTER=$Master DRY_RUN=$DryFlag RESULTS_DIR=$ResultsDir FORCE_RERUN=$ExtraForce INTERACTIVE=false"
    if ($ExtraArgs) {
        $argStr = "$argStr $ExtraArgs"
    }
    $sbtArgs = "run $argStr"
    & $ResolvedSbt --batch $sbtArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Spark stage failed (RUN_MODE=$StageMode, MASTER=$Master, exit=$LASTEXITCODE)"
    }
    $dt = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    Write-Host "<<< [SPARK] RUN_MODE=$StageMode | MASTER=$Master completed in ${dt}s" -ForegroundColor Green
}

$SuiteStart = Get-Date

if ($RunMode -eq "v41") {
    New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

    # Copy unchanged v4.0 artifacts when running full v4.1
    if (-not $DryRun -and (Test-Path $BackupDir)) {
        foreach ($fn in @("scalability_blocks.csv", "scalability_cores.csv", "anomaly_fault_injection.csv", "sklearn_vs_spark.csv")) {
            $srcFile = Join-Path $BackupDir $fn
            if (Test-Path $srcFile) {
                Copy-Item -Path $srcFile -Destination (Join-Path $ResultsDir $fn) -Force
                Write-Host "  [REUSE v4.0] Copied $fn from $BackupDir" -ForegroundColor Yellow
            }
        }
    }

    # 1. Main + baselines + ablation + anomaly + cross_acorn + multiseed + dropped_households
    Invoke-SparkStage -StageMode "full" -Master "local[*]"

    # 2. Apples-to-apples Spark 3-block RF(20,8) + LR parity run
    Invoke-SparkStage -StageMode "spark_3b_parity" -Master "local[*]"

    $AuxOnly = if ($DryRun) { "dm,aci,wape" } else { "dm,aci,wape,mongo" }
} elseif ($RunMode -eq "all") {
    # 1. Main + baselines + ablation + anomaly + cross_acorn + multiseed
    Invoke-SparkStage -StageMode "full" -Master "local[*]"

    # 2. Spark 3-block parity + scalability benchmarks
    Invoke-SparkStage -StageMode "spark_3b_parity" -Master "local[*]"
    if (-not $SkipScale) {
        Invoke-SparkStage -StageMode "scale_blocks" -Master "local[*]"

        $CoreList = if ($DryRun) { @("local[1]", "local[4]") } else { @("local[1]", "local[2]", "local[4]", "local[6]", "local[12]") }
        for ($idx = 0; $idx -lt $CoreList.Count; $idx++) {
            $m = $CoreList[$idx]
            $f = if ($idx -eq 0 -and ($ForceRerun -or $DryRun)) { "true" } else { "false" }
            Invoke-SparkStage -StageMode "scale_cores" -Master $m -ExtraForce $f
        }
    }
    $AuxOnly = ""
} else {
    Invoke-SparkStage -StageMode $RunMode -Master "local[*]"
    $AuxOnly = ""
}

# 3. Auxiliary Python benchmarks (Panel DM, Wilcoxon, ACI, WAPE/Skill, fault-injection, sklearn, MongoDB)
if (-not $SkipAux) {
    Write-Host "`n>>> [PYTHON] Running run_aux_benchmarks.py (results=$ResultsDir, dryRun=$DryRun, only=$AuxOnly)" -ForegroundColor Cyan
    $pyArgs = @("run_aux_benchmarks.py", "--results-dir", $ResultsDir)
    if ($AuxOnly) {
        $pyArgs += @("--only", $AuxOnly)
    }
    if ($DryRun) {
        $pyArgs += "--dry-run"
    }
    $tPy = Get-Date
    & python @pyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python aux benchmark failed (exit=$LASTEXITCODE)"
    }
    $dtPy = [math]::Round(((Get-Date) - $tPy).TotalSeconds, 1)
    Write-Host "<<< [PYTHON] Auxiliary benchmarks completed in ${dtPy}s" -ForegroundColor Green
}

$TotalMin = [math]::Round(((Get-Date) - $SuiteStart).TotalMinutes, 2)
Write-Host "`n==========================================================" -ForegroundColor Green
Write-Host "  SUITE COMPLETE in $TotalMin min! Outputs in: $ResultsDir" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
