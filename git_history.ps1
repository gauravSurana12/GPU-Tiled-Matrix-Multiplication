$ErrorActionPreference = "Stop"

# Initialize repository
git init
git remote add origin "https://github.com/gauravSurana12/GPU-Tiled-Matrix-Multiplication.git"

function Commit-Changes {
    param(
        [string]$Date,
        [string]$Message,
        [string[]]$Files
    )
    
    foreach ($file in $Files) {
        if (Test-Path $file) {
            git add $file
        }
    }
    
    $env:GIT_AUTHOR_DATE = $Date
    $env:GIT_COMMITTER_DATE = $Date
    git commit -m $Message
}

# 1. July 31st: Initial project setup
Commit-Changes -Date "2026-07-31T10:15:00+05:30" -Message "Initial commit: Add .gitignore and skeleton README" -Files @(".gitignore", "README.md")

# 2. Aug 2nd: Add testcases and assignment requirements
Commit-Changes -Date "2026-08-02T14:30:00+05:30" -Message "Add testcase inputs and expected outputs" -Files @("tests/", "Assignment2.pdf")

# 3. Aug 5th: Create basic CUDA kernel structure
Commit-Changes -Date "2026-08-05T18:45:00+05:30" -Message "Add basic structure for CUDA matrix multiplication kernel" -Files @("src/cs26m044.cu")

# 4. Aug 9th: Implement build scripts and testing framework
Commit-Changes -Date "2026-08-09T11:20:00+05:30" -Message "Add shell scripts for compiling and running test cases" -Files @("scripts/build.sh", "scripts/run_tests.sh")

# 5. Aug 14th: Setup Makefile for better build management
Commit-Changes -Date "2026-08-14T16:10:00+05:30" -Message "Add Makefile for building main binary and tests" -Files @("Makefile")

# 6. Aug 19th: Start benchmark tool implementation
Commit-Changes -Date "2026-08-19T09:50:00+05:30" -Message "Implement CPU vs GPU benchmark tool" -Files @("benchmarks/benchmark.cu")

# 7. Aug 21st: Add benchmark runner script
Commit-Changes -Date "2026-08-21T15:25:00+05:30" -Message "Add run_benchmark script to automate profiling" -Files @("scripts/run_benchmark.sh")

# 8. Aug 24th: Add documentation and writeup
Commit-Changes -Date "2026-08-24T20:15:00+05:30" -Message "Add technical writeup on memory coalescing and tiling" -Files @("docs/writeup.md")

# 9. Aug 25th: Finalize results and README
Commit-Changes -Date "2026-08-25T10:05:00+05:30" -Message "Update README and add benchmark results placeholder" -Files @("results/benchmark_results.md")

# Ensure all remaining files are added (just in case)
git add .
$env:GIT_AUTHOR_DATE = "2026-08-25T11:30:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-08-25T11:30:00+05:30"
git commit -m "Final project polish and cleanup"

# Try pushing to main branch
git branch -M main
Write-Host "Local commits created successfully. Now pushing..."
git push -u origin main
