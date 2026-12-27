param([Parameter(Mandatory = $true)][string]$ApiUrl)
$ErrorActionPreference = 'Stop'
if ($ApiUrl -notmatch '^https?://[^\s]+') { throw 'ApiUrl must start with http:// or https://' }
$androidPath = Join-Path $PSScriptRoot 'Frontend Android'
$sdkPath = Join-Path $env:LOCALAPPDATA 'Android/Sdk'
if (-not $env:ANDROID_HOME) { $env:ANDROID_HOME = $sdkPath }
if (-not $env:JAVA_HOME) {
    $portableJdk = Get-ChildItem (Join-Path $PSScriptRoot '../.tools/jdk17') -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($portableJdk) { $env:JAVA_HOME = $portableJdk.FullName }
}
Push-Location $androidPath
try {
    & ./gradlew.bat assembleDebug "-PAPI_BASE_URL=$ApiUrl"
    if ($LASTEXITCODE -ne 0) { throw "Android build failed with code $LASTEXITCODE" }
    Write-Host "APK: $androidPath/app/build/outputs/apk/debug/app-debug.apk"
} finally {
    Pop-Location
}
