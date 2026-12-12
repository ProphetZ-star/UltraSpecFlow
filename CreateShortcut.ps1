param(
    [string]$OutputDirectory = [Environment]::GetFolderPath('DesktopDirectory')
)
$ErrorActionPreference = 'Stop'
$hostExe = Join-Path $env:SystemRoot 'System32\wscript.exe'
$entry = Join-Path $PSScriptRoot 'Start.vbs'
$icon = Join-Path $PSScriptRoot 'trgui\assets\UltraSpecFlow.ico'
foreach ($file in @($hostExe, $entry, $icon)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "未找到 $file，请检查项目位置和 Windows Script Host。"
    }
}
$folder = Get-Item -LiteralPath $OutputDirectory
if (-not $folder.PSIsContainer) { throw '请选择文件夹。' }
$path = Join-Path $folder.FullName 'UltraSpecFlow.lnk'
$shell = New-Object -ComObject WScript.Shell
if (Test-Path -LiteralPath $path) {
    $answer = $shell.Popup("快捷方式已存在。是否更新？$([Environment]::NewLine)$path", 0, 'UltraSpecFlow', 292)
    if ($answer -ne 6) { return }
}
$link = $shell.CreateShortcut($path)
$link.TargetPath = $hostExe
$link.Arguments = '"' + $entry + '"'
$link.WorkingDirectory = [Environment]::GetFolderPath('MyDocuments')
$link.IconLocation = "$icon,0"
$link.Description = 'UltraSpecFlow · 超快光谱数据处理与分析平台'
$link.WindowStyle = 1
$link.Save()
Write-Output "已创建 $path"
