param(
    [ValidateSet("start", "stop", "restart", "status", "logs", "foreground")]
    [string]$Action = "foreground",
    [string]$Profile = $(if ($env:QWEN4_PROFILE) { $env:QWEN4_PROFILE } else { "sc117_nvfp4_1gpu" }),
    [string]$ModelsDir = $(if ($env:QWEN4_MODELS_DIR) { $env:QWEN4_MODELS_DIR } else { Join-Path (Split-Path $PSScriptRoot -Parent) "models" }),
    [string]$Bind = $(if ($env:QWEN4_BIND) { $env:QWEN4_BIND } else { "0.0.0.0:8890" }),
    [int]$Gpus = 0,
    [int]$MaxSeq = 0,
    [int]$MtpDraft = -1,
    [double]$VramBudget = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Bin = Join-Path $Root "target\release\qwen4-engine.exe"
$PidFile = Join-Path $Root "server.pid"
$LogFile = Join-Path $Root "server.log"

if (-not (Test-Path $Bin)) {
    throw "Binary not found: $Bin. Run 'cargo build --release' first."
}

$Model = ""
$Mtp = ""
$Mmproj = ""
$DefaultGpus = 1
$DefaultMaxSeq = 65536
$DefaultMtpDraft = 2

switch ($Profile) {
    { $_ -in @("unbound_nvfp4_1gpu", "unbound_1gpu", "unbound", "coder", "coder_1gpu") } {
        $Model = Join-Path $ModelsDir "unbound-v1.2-q8\Qwen4-35B-A3B-Unbound-v1.2.nvfp4"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "unbound-v1.2-q8\mmproj-BF16.gguf"
        $DefaultGpus = 1
        # 393216 (384K) with automatic Zero-Copy DDR5 QSA KV keeps 256/256 experts + QSA pool indexer in VRAM (~2.5 GiB free WDDM headroom!)
        $DefaultMaxSeq = 393216
        $DefaultMtpDraft = 2
    }
    { $_ -in @("unbound_nvfp4_2gpu", "unbound_2gpu", "coder_2gpu") } {
        $Model = Join-Path $ModelsDir "unbound-v1.2-q8\Qwen4-35B-A3B-Unbound-v1.2.nvfp4"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "unbound-v1.2-q8\mmproj-BF16.gguf"
        $DefaultGpus = 2
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 3
    }
    { $_ -in @("unbound_q8_2gpu", "coder_q8_2gpu") } {
        $Model = Join-Path $ModelsDir "unbound-v1.2-q8\Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "unbound-v1.2-q8\mmproj-BF16.gguf"
        $DefaultGpus = 2
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 2
    }
    { $_ -in @("unbound_q8_1gpu", "coder_q8_1gpu") } {
        $Model = Join-Path $ModelsDir "unbound-v1.2-q8\Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "unbound-v1.2-q8\mmproj-BF16.gguf"
        $DefaultGpus = 1
        $DefaultMaxSeq = 32768
        $DefaultMtpDraft = 0
    }
    { $_ -in @("sc117_nvfp4_1gpu", "sc117_1gpu", "sc117") } {
        $Model = Join-Path $ModelsDir "sc117-ud-q8-k-xl\Qwen4-35B-A3B-SC117.nvfp4"
        $Mtp = Join-Path $ModelsDir "sc117-ud-q8-k-xl\mtp-1207-from-BF16.nvfp4"
        $Mmproj = Join-Path $ModelsDir "sc117-ud-q8-k-xl\mmproj-BF16.gguf"
        $DefaultGpus = 1
        # 131072 (128K) leaves ~1.3 GiB free VRAM on Windows WDDM desktop to prevent paging stalls; pass -MaxSeq 262144 if dedicated GPU
        $DefaultMaxSeq = 131072
        $DefaultMtpDraft = 2
    }
    { $_ -in @("sc117_nvfp4_2gpu", "sc117_2gpu") } {
        $Model = Join-Path $ModelsDir "sc117-ud-q8-k-xl\Qwen4-35B-A3B-SC117.nvfp4"
        $Mtp = Join-Path $ModelsDir "sc117-ud-q8-k-xl\mtp-1207-from-BF16.nvfp4"
        $Mmproj = Join-Path $ModelsDir "sc117-ud-q8-k-xl\mmproj-BF16.gguf"
        $DefaultGpus = 2
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 3
    }
    { $_ -in @("sc117_ud_q8_2gpu", "sc117_q8_2gpu") } {
        $Model = Join-Path $ModelsDir "sc117-ud-q8-k-xl\Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "sc117-ud-q8-k-xl\mmproj-BF16.gguf"
        $DefaultGpus = 2
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 2
    }
    { $_ -in @("sc117_ud_q8_1gpu", "sc117_q8_1gpu") } {
        $Model = Join-Path $ModelsDir "sc117-ud-q8-k-xl\Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "sc117-ud-q8-k-xl\mmproj-BF16.gguf"
        $DefaultGpus = 1
        $DefaultMaxSeq = 32768
        $DefaultMtpDraft = 0
    }
    { $_ -in @("ud_iq4_xs_1gpu", "iq4_1gpu", "1gpu", "q4_1gpu") } {
        $Model = Join-Path $ModelsDir "qwen4-35b-a3b-ud-iq4-xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "qwen4-35b-a3b-ud-iq4-xs\mmproj-BF16.gguf"
        $DefaultGpus = 1
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 2
    }
    { $_ -in @("ud_iq4_xs_q8mtp_1gpu", "iq4_q8_1gpu") } {
        $Model = Join-Path $ModelsDir "qwen4-35b-a3b-ud-iq4-xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        $Mtp = Join-Path $ModelsDir "qwen4-35b-a3b-ud-iq4-xs\mtp-Qwen4-35B-A3B-Q8_0.gguf"
        $Mmproj = Join-Path $ModelsDir "qwen4-35b-a3b-ud-iq4-xs\mmproj-BF16.gguf"
        $DefaultGpus = 1
        $DefaultMaxSeq = 32768
        $DefaultMtpDraft = 2
    }
    { $_ -in @("nvfp4_1gpu", "uncensored_1gpu") } {
        $Model = Join-Path $ModelsDir "qwen4-35b-a3b-uncensored\nvfp4\Qwen4-35B-A3B-Uncensored-from-BF16.nvfp4"
        $Mtp = Join-Path $ModelsDir "qwen4-35b-a3b-uncensored\nvfp4\mtp-MoE-from-BF16.nvfp4"
        $Mmproj = Join-Path $ModelsDir "qwen4-35b-a3b-uncensored\q8_0\mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
        $DefaultGpus = 1
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 2
    }
    { $_ -in @("ud_q4_k_xl_1gpu", "q4_xl_1gpu") } {
        $Model = Join-Path $ModelsDir "qwen4-35b-a3b-ud-q4-k-xl\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        $Mtp = ""
        $Mmproj = Join-Path $ModelsDir "qwen4-35b-a3b-ud-q4-k-xl\mmproj-BF16.gguf"
        $DefaultGpus = 1
        $DefaultMaxSeq = 32768
        $DefaultMtpDraft = 3
    }
    { $_ -in @("ud_q4_k_xl", "q4", "unsloth") } {
        $Model = Join-Path $ModelsDir "qwen4-35b-a3b-ud-q4-k-xl\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        $Mtp = Join-Path $ModelsDir "qwen4-35b-a3b-ud-q4-k-xl\mtp-Qwen4-35B-A3B-Q8_0.gguf"
        $Mmproj = Join-Path $ModelsDir "qwen4-35b-a3b-ud-q4-k-xl\mmproj-BF16.gguf"
        $DefaultGpus = 2
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 3
    }
    { $_ -in @("nvfp4_uncensored", "nvfp4", "uncensored") } {
        $Model = Join-Path $ModelsDir "qwen4-35b-a3b-uncensored\nvfp4\Qwen4-35B-A3B-Uncensored-from-BF16.nvfp4"
        $Mtp = Join-Path $ModelsDir "qwen4-35b-a3b-uncensored\nvfp4\mtp-MoE-from-BF16.nvfp4"
        $Mmproj = Join-Path $ModelsDir "qwen4-35b-a3b-uncensored\q8_0\mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
        $DefaultGpus = 2
        $DefaultMaxSeq = 262144
        $DefaultMtpDraft = 3
    }
    default {
        throw "Unknown profile '$Profile' (use unbound_nvfp4_1gpu, unbound_nvfp4_2gpu, unbound_q8_2gpu, unbound_q8_1gpu, sc117_nvfp4_1gpu, sc117_nvfp4_2gpu, sc117_ud_q8_2gpu, sc117_ud_q8_1gpu, nvfp4_1gpu, ud_iq4_xs_1gpu, ud_iq4_xs_q8mtp_1gpu, ud_q4_k_xl_1gpu, ud_q4_k_xl, or nvfp4_uncensored)"
    }
}

$UseGpus = if ($Gpus -gt 0) { $Gpus } else { $DefaultGpus }
$UseMaxSeq = if ($MaxSeq -gt 0) { $MaxSeq } else { $DefaultMaxSeq }
$UseMtpDraft = if ($MtpDraft -ge 0) { $MtpDraft } else { $DefaultMtpDraft }

$ArgsList = @("serve", "--model", $Model, "--mtp-draft", "$UseMtpDraft", "--gpus", "$UseGpus", "--max-seq", "$UseMaxSeq", "--bind", $Bind)
if ($VramBudget -gt 0) { $ArgsList += @("--vram-budget", "$VramBudget") }
if ($Mtp) { $ArgsList += @("--mtp", $Mtp) }
if ($Mmproj) { $ArgsList += @("--mmproj", $Mmproj) }

function Get-RunningPid {
    if (Test-Path $PidFile) {
        $p = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
        if ($p -and (Get-Process -Id $p -ErrorAction SilentlyContinue)) {
            return [int]$p
        }
    }
    return $null
}

switch ($Action) {
    "foreground" {
        Write-Host "Starting qwen4-engine ($Profile, gpus=$UseGpus, max_seq=$UseMaxSeq) on $Bind..."
        & $Bin @ArgsList
    }
    "start" {
        $existing = Get-RunningPid
        if ($existing) {
            Write-Host "qwen4-engine already running (PID $existing)"
            exit 0
        }
        $proc = Start-Process -FilePath $Bin -ArgumentList $ArgsList -RedirectStandardOutput $LogFile -RedirectStandardError "$LogFile.err" -PassThru -WindowStyle Hidden
        $proc.Id | Set-Content $PidFile
        Write-Host "Started qwen4-engine (PID $($proc.Id), profile=$Profile, gpus=$UseGpus, max_seq=$UseMaxSeq) on $Bind"
    }
    "stop" {
        $existing = Get-RunningPid
        if ($existing) {
            Stop-Process -Id $existing -Force -ErrorAction SilentlyContinue
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped PID $existing"
        } else {
            Write-Host "Not running"
        }
    }
    "restart" {
        & $PSCommandPath -Action stop -Profile $Profile -ModelsDir $ModelsDir -Bind $Bind
        Start-Sleep -Seconds 1
        & $PSCommandPath -Action start -Profile $Profile -ModelsDir $ModelsDir -Bind $Bind -Gpus $Gpus -MaxSeq $MaxSeq -MtpDraft $MtpDraft -VramBudget $VramBudget
    }
    "status" {
        $existing = Get-RunningPid
        if ($existing) { Write-Host "RUNNING (PID $existing)" } else { Write-Host "STOPPED" }
    }
    "logs" {
        if (Test-Path $LogFile) { Get-Content $LogFile -Tail 60 }
        if (Test-Path "$LogFile.err") { Get-Content "$LogFile.err" -Tail 60 }
    }
}
