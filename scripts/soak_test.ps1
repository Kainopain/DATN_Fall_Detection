# Soak test: chạy web app với video lặp liên tục N phút, mỗi 30 s ghi trạng thái/FPS/bộ nhớ.
#   powershell -ExecutionPolicy Bypass -File scripts\soak_test.ps1 -Minutes 30 -Video data/interim/urfall/videos/adl-35.mkv
param([int]$Minutes = 30, [string]$Video = "data/interim/urfall/videos/adl-35.mkv", [int]$Port = 8010)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = "reports\metrics\soak_test.csv"
"time,elapsed_min,state,fps,e2e_ms,pose_ms,frames,mem_mb,events,error" | Out-File -Encoding utf8 $out
$p = Start-Process -PassThru -WindowStyle Hidden -FilePath ".\.venv\Scripts\python.exe" `
     -ArgumentList "-m","app.main","--port",$Port,"--source",$Video,"--autostart" `
     -RedirectStandardOutput "reports\soak_server.log" -RedirectStandardError "reports\soak_server.err"
Start-Sleep 15
$s = New-Object Microsoft.PowerShell.Commands.WebRequestSession
$null = Invoke-RestMethod "http://127.0.0.1:$Port/api/login" -Method Post -ContentType "application/json" `
        -Body '{"username":"admin","password":"admin123"}' -WebSession $s
$t0 = Get-Date
while (((Get-Date) - $t0).TotalMinutes -lt $Minutes) {
    $el = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 10
        $ev = (Invoke-RestMethod "http://127.0.0.1:$Port/api/events?size=1" -WebSession $s -TimeoutSec 10).total
        # venv python.exe là launcher → đo tiến trình python thật (bộ nhớ lớn nhất cùng dòng lệnh)
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*app.main*--port*$Port*" }
        $mem = [math]::Round((($procs | ForEach-Object { (Get-Process -Id $_.ProcessId).WorkingSet64 }) | Measure-Object -Maximum).Maximum / 1MB, 1)
        $c = $h.camera
        "$(Get-Date -Format s),$el,$($c.state),$($c.fps),$($c.e2e_ms),$($c.pose_ms),$($c.frames),$mem,$ev,$($c.error)" | Out-File -Append -Encoding utf8 $out
    } catch {
        "$(Get-Date -Format s),$el,DOWN,,,,,,,$($_.Exception.Message)" | Out-File -Append -Encoding utf8 $out
    }
    Start-Sleep 30
}
Stop-Process -Id $p.Id -Force
"done" | Out-File -Append -Encoding utf8 $out
