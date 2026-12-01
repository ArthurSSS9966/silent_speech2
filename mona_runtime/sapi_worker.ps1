$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$voice = New-Object -ComObject SAPI.SpVoice
try {
    [Console]::WriteLine((@{ready=$true; voice=$voice.Voice.GetDescription(); rate=$voice.Rate; volume=$voice.Volume} | ConvertTo-Json -Compress))
    while ($null -ne ($line = [Console]::ReadLine())) {
        $request = $line | ConvertFrom-Json
        if ($request.stop) { break }
        $stream = New-Object -ComObject SAPI.SpFileStream
        $timer = [Diagnostics.Stopwatch]::StartNew()
        try {
            $stream.Format.Type = 22
            $stream.Open($request.path, 3, $false)
            $voice.AudioOutputStream = $stream
            [void]$voice.Speak($request.text)
            $stream.Close()
            [Console]::WriteLine((@{id=$request.id; path=$request.path; voice=$voice.Voice.GetDescription(); synthesis_seconds=$timer.Elapsed.TotalSeconds} | ConvertTo-Json -Compress))
        } finally {
            [void][Runtime.InteropServices.Marshal]::ReleaseComObject($stream)
        }
    }
} finally {
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($voice)
}
