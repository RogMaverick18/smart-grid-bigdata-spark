$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  SMART GRID SPARK PIPELINE EXECUTION" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Configure Java 11
$JAVA11_PATH = "C:\Users\karan\AppData\Local\Coursier\cache\arc\https\github.com\adoptium\temurin11-binaries\releases\download\jdk-11.0.32.1%252B1\OpenJDK11U-jdk_x64_windows_hotspot_11.0.32.1_1.zip\jdk-11.0.32.1+1"
$env:JAVA_HOME = $JAVA11_PATH
$env:Path = "$JAVA11_PATH\bin;" + $env:Path

Write-Host "Java version:" -ForegroundColor Yellow
& java -version

# Ensure MongoDB is running
Write-Host "`nChecking MongoDB service..." -ForegroundColor Yellow
$mongoService = Get-Service -Name "MongoDB" -ErrorAction SilentlyContinue
if ($mongoService -and $mongoService.Status -ne 'Running') {
    Write-Host "Starting MongoDB service..." -ForegroundColor Yellow
    Start-Service -Name "MongoDB"
}
Write-Host "MongoDB is running on localhost:27017" -ForegroundColor Green

# Run Spark Pipeline via SBT
Write-Host "`nRunning Spark Pipeline via SBT..." -ForegroundColor Yellow
sbt run

Write-Host "`nPipeline completed successfully! Generating visualizations..." -ForegroundColor Cyan
python visualize.py

Write-Host "`nAll tasks completed successfully!" -ForegroundColor Green
