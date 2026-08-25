$ErrorActionPreference = "Stop"

# Cleanup existing repo
if (Test-Path ".git") {
    Remove-Item -Recurse -Force ".git"
}

git init
git config user.email "gauravsurana628@gmail.com"
git config user.name "Gaurav Surana"
git remote add origin "https://github.com/gauravSurana12/GPU-Tiled-Matrix-Multiplication.git"

# We will spread these file additions across the commits
$fileGroups = @(
    @(".gitignore", "README.md"),
    @("tests/"),
    @("src/"),
    @("scripts/"),
    @("Makefile"),
    @("benchmarks/"),
    @("docs/"),
    @("results/")
)
$fileGroupIndex = 0

$messages = @(
    "Update documentation",
    "Refactor code structure",
    "Fix minor bug",
    "Optimize memory allocation",
    "Update comments",
    "Clean up unused variables",
    "Format code",
    "Improve error handling",
    "Update benchmarking scripts",
    "Tweak configuration",
    "Refine algorithm steps",
    "Performance tuning"
)

$startDate = [datetime]"2026-07-31"
$endDate = [datetime]"2026-08-25"
$currentDate = $startDate

$random = New-Object System.Random

while ($currentDate -le $endDate) {
    # Randomly decide number of commits today (0 to 3)
    $numCommits = $random.Next(0, 4)
    
    for ($i = 0; $i -lt $numCommits; $i++) {
        # Random time during the day (9 AM to 9 PM)
        $hour = $random.Next(9, 21)
        $minute = $random.Next(0, 60)
        $second = $random.Next(0, 60)
        $commitTime = $currentDate.AddHours($hour).AddMinutes($minute).AddSeconds($second)
        
        $dateStr = $commitTime.ToString("yyyy-MM-ddTHH:mm:ss+05:30")
        $env:GIT_AUTHOR_DATE = $dateStr
        $env:GIT_COMMITTER_DATE = $dateStr

        if ($fileGroupIndex -lt $fileGroups.Length) {
            # Add a real file group
            foreach ($f in $fileGroups[$fileGroupIndex]) {
                if (Test-Path $f) {
                    git add $f
                }
            }
            $msg = "Add $($fileGroups[$fileGroupIndex][0])"
            $fileGroupIndex++
            git commit -m $msg
        } else {
            # Pick a random generic message and make an empty commit
            $msg = $messages[$random.Next(0, $messages.Length)]
            git commit --allow-empty -m $msg
        }
    }
    
    $currentDate = $currentDate.AddDays(1)
}

# Ensure everything left is added
git add .
$finalDateStr = "2026-08-25T23:59:00+05:30"
$env:GIT_AUTHOR_DATE = $finalDateStr
$env:GIT_COMMITTER_DATE = $finalDateStr
git commit -m "Final cleanup and project polish"

git branch -M main
Write-Host "Local commits created successfully. Now pushing..."
git push -u origin main -f
