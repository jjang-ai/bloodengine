# BloodEngine Windows Helper Installer (PowerShell)
# Usage: irm https://bloodengine.ai/install.ps1 | iex
# Licensed under the MIT License.

$ErrorActionPreference = "Stop"

Write-Host "[bloodengine] Probing Windows GPU environment..." -ForegroundColor Cyan

$gpus = @()
try {
    $gpus = Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name
} catch {}

foreach ($g in $gpus) {
    Write-Host "  GPU: $g"
}

$hasBlackwell = ($gpus -join "`n") -match "RTX 50|RTX PRO [56]000|Blackwell|GB300|B200|B300"
$hasVulkan = [bool](Get-Command vulkaninfo -ErrorAction SilentlyContinue)

if ($hasBlackwell) {
    Write-Host ""
    Write-Host "[bloodengine] NVIDIA Blackwell GPU detected." -ForegroundColor Green
    Write-Host "  There is no prebuilt Windows binary yet. Build from source in one of two ways:"
    Write-Host "  Option A (Native Windows 11, new): https://github.com/jjang-ai/bloodengine/blob/main/docs/ROADMAP.md#rtx-50-in-windows-itself"
    Write-Host "  Option B (WSL2 Ubuntu 24.04):"
    Write-Host "    1. Install Ubuntu in WSL:  wsl --install -d Ubuntu-24.04"
    Write-Host "    2. Inside Ubuntu run:      curl -fsSL https://bloodengine.ai/install.sh | sh"
    Write-Host "  Full guide: https://bloodengine.ai/install.md"
} else {
    Write-Host ""
    Write-Host "[bloodengine] AMD / Intel / Older NVIDIA GPU detected -> Vulkan Engine path." -ForegroundColor Green
    if ($hasVulkan) {
        Write-Host "  Vulkan CLI tools found (vulkaninfo available)."
    } else {
        Write-Host "  Install the Vulkan SDK from https://vulkan.lunarg.com/ and Visual Studio Build Tools (C++)."
    }
    Write-Host "  Quick check commands (in x64 Native Tools Command Prompt):"
    Write-Host "    git clone https://github.com/jjang-ai/bloodengine.git"
    Write-Host "    cd bloodengine"
    Write-Host "    cmake -G Ninja -S native/vulkan -B native/vulkan/build -DCMAKE_BUILD_TYPE=Release"
    Write-Host "    cmake --build native/vulkan/build"
    Write-Host '  Then run the Vulkan ops check (PowerShell):'
    Write-Host '    $env:BE_VULKAN_CPU_ONLY="0"; $env:BE_VULKAN_DEVICE="0"; .\native\vulkan\build\be_vulkan_ops_test.exe'
    Write-Host "  Full guide: https://bloodengine.ai/install.md"
}
