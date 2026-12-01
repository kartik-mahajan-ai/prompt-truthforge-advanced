# Convert every .docx (Word) and .pptx (PowerPoint) in submit/ to PDF.
# Run after build_m2_docs.py / build_m3_docs.py / build_m3_slides.py.
#   powershell -File code/export_pdfs.ps1                       (every file)
#   powershell -File code/export_pdfs.ps1 -Only "PE-B01-34_B01-12*"   (Milestone 3 files only)
param([string]$Only = "*")
$sub = Join-Path (Split-Path $PSScriptRoot -Parent) "submit"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    Get-ChildItem -Path $sub -Filter *.docx | Where-Object { $_.Name -notlike '~$*' -and $_.Name -like $Only } | ForEach-Object {
        $doc = $word.Documents.Open($_.FullName, $false, $false)
        # fill the contents page and page numbers, then save so the .docx matches the PDF
        foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
        $doc.Fields.Update() | Out-Null
        $doc.Save()
        $pdf = [IO.Path]::ChangeExtension($_.FullName, ".pdf")
        $doc.SaveAs2($pdf, 17)
        "{0}: {1} pages" -f (Split-Path $pdf -Leaf), $doc.ComputeStatistics(2)
        $doc.Close(0)
    }
} finally { $word.Quit() }

$pptxFiles = Get-ChildItem -Path $sub -Filter *.pptx | Where-Object { $_.Name -notlike '~$*' -and $_.Name -like $Only }
if ($pptxFiles) {
    $ppt = New-Object -ComObject PowerPoint.Application
    try {
        $pptxFiles | ForEach-Object {
            $deck = $ppt.Presentations.Open($_.FullName, $true, $false, $false)
            $pdf = [IO.Path]::ChangeExtension($_.FullName, ".pdf")
            $deck.SaveAs($pdf, 32)   # ppSaveAsPDF
            "{0}: {1} slides" -f (Split-Path $pdf -Leaf), $deck.Slides.Count
            $deck.Close()
        }
    } finally { $ppt.Quit() }
}
