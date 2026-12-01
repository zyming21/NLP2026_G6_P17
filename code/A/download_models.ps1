# Downloads the three files used by the group's frozen experiment setup.
# Official release and SHA256 sources:
# https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12242
# https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/blob/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
# HF-Mirror is a THIRD-PARTY mirror, not an official Hugging Face service.

[CmdletBinding()]
param(
    [string]$Destination = '',
    [ValidateSet('Official', 'HF-Mirror')]
    [string]$ModelSource = 'Official',
    [ValidateRange(1, 20)]
    [int]$MaxAttempts = 5,
    [string]$Proxy = '',
    [switch]$NoProxy,
    [switch]$ListOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = $PSScriptRoot
}
$Destination = [System.IO.Path]::GetFullPath($Destination)

function ConvertTo-DownloadProxy {
    param([string]$Address)
    if ([string]::IsNullOrWhiteSpace($Address)) { return '' }
    $normalized = $Address.Trim()
    if ($normalized -notmatch '^[a-z][a-z0-9+.-]*://') {
        $normalized = 'http://' + $normalized
    }
    $parsed = $null
    if (-not [uri]::TryCreate($normalized, [UriKind]::Absolute, [ref]$parsed) -or
        [string]::IsNullOrWhiteSpace($parsed.Host) -or
        $parsed.Scheme -notin @('http', 'https', 'socks4', 'socks4a', 'socks5', 'socks5h')) {
        throw 'Invalid proxy address. Example: http://127.0.0.1:7897'
    }
    return $normalized
}

function Get-WindowsDownloadProxy {
    # curl does not read Windows Internet Settings itself. Only use an enabled
    # manual proxy; PAC/WPAD configuration is left to the normal curl environment.
    try {
        $key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings'
        $enabled = Get-ItemPropertyValue -LiteralPath $key -Name ProxyEnable -ErrorAction Stop
        if ($enabled -ne 1) { return '' }
        $server = [string](Get-ItemPropertyValue -LiteralPath $key -Name ProxyServer -ErrorAction Stop)
        if ($server.Contains('=')) {
            $mapping = @{}
            foreach ($entry in $server.Split(';')) {
                $pair = $entry.Split(@('='), 2, [StringSplitOptions]::None)
                if ($pair.Count -eq 2) { $mapping[$pair[0].Trim().ToLowerInvariant()] = $pair[1].Trim() }
            }
            if ($mapping.ContainsKey('https')) { $server = $mapping['https'] }
            elseif ($mapping.ContainsKey('http')) { $server = $mapping['http'] }
            else { return '' }
        }
        return ConvertTo-DownloadProxy -Address $server
    }
    catch { return '' }
}

if ($NoProxy -and -not [string]::IsNullOrWhiteSpace($Proxy)) {
    throw 'Use either -Proxy or -NoProxy, not both.'
}
$transportArgs = @()
$transportLabel = 'curl environment/default connection'
if ($NoProxy) {
    $transportArgs = @('--noproxy', '*')
    $transportLabel = 'direct connection (-NoProxy)'
}
else {
    $effectiveProxy = ''
    $proxyOrigin = 'Windows system proxy'
    if (-not [string]::IsNullOrWhiteSpace($Proxy)) {
        $effectiveProxy = ConvertTo-DownloadProxy -Address $Proxy
        $proxyOrigin = 'explicit proxy'
    }
    else { $effectiveProxy = Get-WindowsDownloadProxy }
    if (-not [string]::IsNullOrWhiteSpace($effectiveProxy)) {
        # Bypass only the mirror host, so any redirect to an overseas CDN can
        # still use the proxy. Avoid empty native arguments on PowerShell 5.1.
        $transportArgs = @('--proxy', $effectiveProxy, '--noproxy', 'localhost,127.0.0.1,::1,hf-mirror.com')
        $proxyDisplayUri = [uri]$effectiveProxy
        $transportLabel = $proxyOrigin + ': ' + $proxyDisplayUri.Scheme + '://' + $proxyDisplayUri.Host + ':' + $proxyDisplayUri.Port
    }
}

$releaseBase = 'https://github.com/ggml-org/llama.cpp/releases/download/b12242'
$modelPath = 'bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf'
$modelUrls = @("https://huggingface.co/$modelPath")
if ($ModelSource -eq 'HF-Mirror') {
    $modelUrls = @("https://hf-mirror.com/$modelPath", "https://huggingface.co/$modelPath")
}

$files = @(
    [pscustomobject]@{
        Name = 'llama-b12242-bin-win-cuda-13.5-x64.zip'
        Folder = 'downloads'
        Urls = @("$releaseBase/llama-b12242-bin-win-cuda-13.5-x64.zip")
        Sha256 = '1ecfb98a504570511abe2273cc4a037ac23fe8377ad2eb389b87938d4e61d724'
    },
    [pscustomobject]@{
        Name = 'cudart-llama-bin-win-cuda-13.5-x64.zip'
        Folder = 'downloads'
        Urls = @("$releaseBase/cudart-llama-bin-win-cuda-13.5-x64.zip")
        Sha256 = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
    },
    [pscustomobject]@{
        Name = 'Qwen2.5-7B-Instruct-Q4_K_M.gguf'
        Folder = 'models'
        Urls = $modelUrls
        Sha256 = '65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423'
    }
)

function Test-DownloadHash {
    param([string]$Path, [string]$Expected)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ieq $Expected
}

function Move-DownloadAside {
    param([string]$Path)
    # Preserve a bad or non-resumable file instead of deleting or overwriting it.
    $suffix = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0, 8)
    $savedPath = $Path + '.saved_' + $suffix
    Move-Item -LiteralPath $Path -Destination $savedPath
    Write-Host "Preserved previous file: $savedPath" -ForegroundColor Yellow
}

function Receive-ExperimentFile {
    param($Item, [int]$Index, [int]$Count)

    $folder = Join-Path $Destination $Item.Folder
    [void][System.IO.Directory]::CreateDirectory($folder)
    $target = Join-Path $folder $Item.Name
    $partial = $target + '.part'

    Write-Host ''
    Write-Host "========== [$Index/$Count] $($Item.Name) ==========" -ForegroundColor Cyan
    Write-Host "Save to: $target"

    if (Test-Path -LiteralPath $target -PathType Leaf) {
        Write-Host 'Checking existing file SHA256 ...'
        if (Test-DownloadHash -Path $target -Expected $Item.Sha256) {
            Write-Host 'Already downloaded and verified; skipped.' -ForegroundColor Green
            return
        }
        Move-DownloadAside -Path $target
    }

    foreach ($url in $Item.Urls) {
        Write-Host "Source: $url"
        for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
            $resumeBytes = 0L
            if (Test-Path -LiteralPath $partial -PathType Leaf) {
                $resumeBytes = (Get-Item -LiteralPath $partial).Length
            }
            Write-Host "Attempt $attempt/$MaxAttempts; resuming from $resumeBytes bytes."
            Write-Host 'curl progress: percent / bytes / speed / estimated time remaining'

            # Keep curl's native stderr attached to the console for live progress.
            # Each retry starts a new curl process so resume offsets are recalculated.
            # Explicit/Windows proxy settings are applied below; otherwise curl's
            # normal proxy environment variables still work.
            $curlArgs = @(
                '--disable', '--location', '--fail',
                '--proto', '=https', '--proto-redir', '=https',
                '--connect-timeout', '20',
                '--speed-limit', '1024', '--speed-time', '60',
                '--header', 'Accept-Encoding: identity',
                '--header', 'Cache-Control: no-cache',
                '--output', $partial, '--write-out', '%{http_code}'
            )
            $curlArgs += $transportArgs
            if ($resumeBytes -gt 0) { $curlArgs += @('--continue-at', '-') }
            $curlArgs += @('--url', $url)

            $httpStatus = & curl.exe @curlArgs
            $curlExit = $LASTEXITCODE
            Write-Host ''

            # A complete .part file may survive a previous interruption just before
            # the rename; servers can then return HTTP 416 rather than 200/206.
            $rangeProblem = ($curlExit -eq 33 -or "$httpStatus" -eq '416')
            if ($curlExit -eq 0 -or $rangeProblem) {
                Write-Host 'Checking SHA256 (large files can take a little while) ...'
                if (Test-DownloadHash -Path $partial -Expected $Item.Sha256) {
                    Move-Item -LiteralPath $partial -Destination $target
                    Write-Host 'Download complete; SHA256 verified.' -ForegroundColor Green
                    return
                }
                if (Test-Path -LiteralPath $partial -PathType Leaf) {
                    Move-DownloadAside -Path $partial
                }
                if (-not $rangeProblem) {
                    Write-Warning 'SHA256 mismatch. This file will not be used.'
                    # Try another explicitly configured source, if there is one.
                    break
                }
                Write-Warning 'Server refused resume. The next attempt starts from zero.'
            }
            else {
                Write-Warning "Download interrupted (curl=$curlExit, HTTP=$httpStatus). Partial data kept."
            }

            if ($attempt -lt $MaxAttempts) { Start-Sleep -Seconds 3 }
        }
        Write-Warning 'Source did not finish; trying the next source, if configured.'
    }

    throw "Could not download $($Item.Name). Re-run this script to resume."
}

Write-Host 'GSM8K experiment downloads: llama.cpp b12242 + Qwen2.5 Q4_K_M' -ForegroundColor Cyan
Write-Host "Destination: $Destination"
Write-Host "Model source: $ModelSource"
Write-Host "Connection: $transportLabel"
if ($transportArgs -contains '--proxy') {
    Write-Host 'HF-Mirror host bypasses the proxy; redirected overseas CDN hosts may use it.'
}
if ($ModelSource -eq 'HF-Mirror') {
    Write-Host 'HF-Mirror is THIRD-PARTY; official Hugging Face is the fallback.' -ForegroundColor Yellow
}

if ($ListOnly) {
    foreach ($item in $files) {
        Write-Host ''
        Write-Host $item.Name
        Write-Host ('  Target: ' + (Join-Path (Join-Path $Destination $item.Folder) $item.Name))
        Write-Host ('  SHA256: ' + $item.Sha256)
        foreach ($url in $item.Urls) { Write-Host "  URL: $url" }
    }
    return
}

[void](Get-Command curl.exe -CommandType Application -ErrorAction Stop)
Write-Host 'Transfers are sequential. Ctrl+C stops; running again resumes .part files.'
Write-Host 'All three files are verified against SHA256 published by their official hosts.'

for ($i = 0; $i -lt $files.Count; $i++) {
    Receive-ExperimentFile -Item $files[$i] -Index ($i + 1) -Count $files.Count
}

Write-Host ''
Write-Host 'All three files downloaded and verified.' -ForegroundColor Green
Write-Host "ZIP files: $(Join-Path $Destination 'downloads')"
Write-Host "GGUF model: $(Join-Path $Destination 'models')"
Write-Host 'Extract both ZIP files into the same llama folder before starting llama-server.'
