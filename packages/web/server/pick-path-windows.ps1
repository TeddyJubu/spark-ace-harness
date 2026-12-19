$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$options = $env:SPARKACEHARNESS_PICK | ConvertFrom-Json
$owner = [System.Windows.Forms.Form]::new()
$owner.ShowInTaskbar = $false
$owner.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::None
$owner.Size = [System.Drawing.Size]::new(1, 1)
$owner.Opacity = 0
$owner.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
$owner.TopMost = $true
try {
    if ($options.mode -eq 'directory') {
        $dialog = [System.Windows.Forms.FolderBrowserDialog]::new()
        $dialog.Description = $options.title
        if ($options.start) { $dialog.SelectedPath = $options.start }
    } else {
        $dialog = [System.Windows.Forms.OpenFileDialog]::new()
        $dialog.Title = $options.title
        if ($options.start) { $dialog.InitialDirectory = $options.start }
        if ($options.extensions.Count) {
            $patterns = ($options.extensions | ForEach-Object { "*.$_" }) -join ';'
            $dialog.Filter = "$patterns|$patterns"
        }
    }
    # Show the transparent owner so the native modal dialog inherits its topmost window style.
    $owner.Show()
    $owner.Activate()
    if ($dialog.ShowDialog($owner) -ne [System.Windows.Forms.DialogResult]::OK) { 'null' }
    elseif ($options.mode -eq 'directory') { ConvertTo-Json -Compress -InputObject $dialog.SelectedPath }
    else { ConvertTo-Json -Compress -InputObject $dialog.FileName }
} finally {
    if ($dialog) { $dialog.Dispose() }
    $owner.Dispose()
}
